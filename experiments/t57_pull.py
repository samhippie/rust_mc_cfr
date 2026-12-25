"""Topic 57: is the pull towards an older copy best eased, kept or tightened at the end of training? Runs, analysis, verdicts

    python experiments/t57_pull.py hashes --fresh   draws 311 to 390 against each other and against all chain draws before them
    python experiments/t57_pull.py time --fresh     draw 311 in every cell: seconds, and a price for the rest. Prints no result
    python experiments/t57_pull.py run --fresh      all cells: draws 311 to 390, two seeds, three pulls
    python experiments/t57_pull.py traits --fresh   which of the games must mix (topic 49's t49_traits.py) -> results/t57-traits.csv
    python experiments/t57_pull.py tables           effects, bands, verdicts, curves, picture -> results/t57-*
    python experiments/t57_pull.py status

Plan and amendments: research_topics_6/57-ease-keep-or-tighten.md in claude-scratch. The program is examples/t57_pull.rs, the games are topic 44's (44-pilot/chain.py, imported). A part is one draw, one
seed and one pull with both trunks and all branches; one that is there isn't made again, so every call can be ended and repeated. Everything is in F:/claude-hdd-scratch/rust_mc_cfr-lab/t57.
Fresh draws are refused without --fresh.

PROCESSES. Idle priority, one thread and one core each: 20 and 22, or those T57_CORES names. Two at a time, one while another session trains: a Python process whose command line names randbats9 or
pokesim-learner, or a training log that is still being written. Nothing starts above 0.8 core-hours (spent.csv counts the parts, this driver and the tests).

WORDS. ERROR of a cell and draw: NashConv over the payoff range, median of five readings, mean of the two seeds. EFFECT of a branch: the mean of its errors over the draws, divided by that of `keep`.
BAND: 5% to 95% of 10,000 redrawings of the draws, the same ones for all halves of a comparison. Beside it GEOMETRIC, the geometric mean over the draws of branch over `keep`, seeds averaged in
logarithms as in topic 49, and ADDED, the mean of the branch less that of `keep`. READ: `800` after the short trunk at passes 20 to 100 of the rest, `3200 early` the same after the long one,
`3200` at passes 920 to 1,000. `begun` is the average that begins as the policy its part starts from (judged), `empty` topic 49's.
"""
import ctypes
import hashlib
import json
import math
import msvcrt
import os
import re
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(1, "C:/Users/Sam/repos/claude-scratch/research_topics_3/44-pilot")

import numpy as np
import pandas as pd

HOME = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t57")
EXE = HOME / "bin" / "t57_pull-5b520e2+t57.exe"
RESULTS = Path(__file__).resolve().parent.parent / "results"
LOGS = Path("D:/claud-ssd-scratch/randbats9/learn/runs")                   # read only: the ML session's
IDLE = 0x40
STEP, SHARE, BATCH = 3.7, 0.05, 100
PULLS, BRANCHES, POLICIES = (0.027, 0.045, 0.1), ("keep", "ease", "tighten"), ("begun", "empty", "last")
USED, FRESH, SEEDS = range(1, 13), range(311, 391), (1, 2)
READ = {"800": (800, range(20, 101, 20)), "3200 early": (3200, range(20, 101, 20)), "3200": (3200, range(920, 1001, 20))}
LIMIT = 0.8 * 3600
CORES = tuple(map(int, os.environ.get("T57_CORES", "20,22").split(",")))[:2]
KEYS = ["policy", "pull", "read", "branch"]


def idle():
    k = ctypes.WinDLL("kernel32")
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetPriorityClass.argtypes, k.GetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32], [ctypes.c_void_p]
    k.SetPriorityClass(k.GetCurrentProcess(), IDLE)
    assert k.GetPriorityClass(k.GetCurrentProcess()) == IDLE
    pin(-1, *CORES)


def pin(handle, *cores):
    assert ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(handle), ctypes.c_size_t(sum(1 << c for c in cores)))


def processor(p):
    """The processor time of a finished process, in seconds"""
    a = [wintypes.FILETIME() for _ in range(4)]
    assert ctypes.windll.kernel32.GetProcessTimes(wintypes.HANDLE(int(p._handle)), *map(ctypes.byref, a))
    return sum((x.dwHighDateTime << 32) + x.dwLowDateTime for x in a[2:]) / 1e7


def note(what, seconds):
    HOME.mkdir(exist_ok=True)
    with open(HOME / "spent.csv", "a") as f:
        f.write(f"{what},{seconds:.3f}\n")


def notes():
    f = HOME / "spent.csv"
    return [(a, float(b)) for a, b in (x.rsplit(",", 1) for x in f.read_text().splitlines())] if f.exists() else []


def spent():
    return sum(b for _, b in notes())


# ---------------------------------------------------------------- the machine


def trainers():
    """Another session's training: (process id, start of its command line) of Python processes that name its folders, and the log if one is being written"""
    ask = "Get-CimInstance Win32_Process -Filter \"Name like 'py%'\" | ForEach-Object { \"$($_.ProcessId)`t$($_.CommandLine)\" }"
    p = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", ask], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, creationflags=IDLE)
    out, err = p.communicate()
    if p.returncode:
        raise RuntimeError(f"can't see the processes: {err[-300:]}")
    note("look", processor(p))
    there = [f"process {a}" for a, _, b in (x.partition("\t") for x in out.splitlines()) if "randbats9" in b.lower() or "pokesim-learner" in b.lower()]
    logs = sorted(LOGS.glob("*/log.jsonl"), key=lambda p: p.stat().st_mtime)
    if logs and time.time() - logs[-1].stat().st_mtime < 300:
        there.append(f"log {logs[-1].parent.name}")
    return there


# ---------------------------------------------------------------- runs


def tree(draw, fresh=False):
    """The game's file, written if it isn't there"""
    if draw not in USED and not fresh:
        raise SystemExit(f"draw {draw} isn't one of 1 to 12: refused without --fresh")
    from chain import moves, write
    p = HOME / "trees" / f"chain-{draw}-2.tree"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        write(p.with_suffix(".tmp"), moves(draw), 2)
        p.with_suffix(".tmp").replace(p)
    return f"file:{p.as_posix()}"


def name(job):
    return "{}-{}-{}".format(*job)


def part(job):
    return HOME / "parts" / f"{name(job)}.csv"


def jobs(draws=FRESH):
    return [(pull, d, s) for d in draws for pull in PULLS for s in SEEDS]


def command(job, fresh=False):
    pull, draw, seed = job
    return [str(EXE), "run", tree(draw, fresh), str(STEP), str(pull), str(SHARE), str(BATCH), str(seed), ",".join(BRANCHES)]


def run(wanted):
    """The parts that aren't there, in the given order. True if all are"""
    (HOME / "parts").mkdir(parents=True, exist_ok=True)
    queue, running, begun, looked, most, said, stop = [j for j in wanted if not part(j).exists()], {}, time.time(), 0.0, 0, None, None
    total, dearest = spent(), max([b for a, b in notes() if a.startswith("part ")], default=1.0)
    while queue or running:
        for core, (p, job, out) in list(running.items()):
            if p.poll() is None:
                continue
            del running[core]
            out.close()
            cpu = processor(p)
            if p.returncode:
                stop = f"{job} failed: {p.stderr.read()[-400:]}"
                continue
            part(job).with_suffix(".tmp").replace(part(job))
            note(f"part {name(job)}", cpu)
            total, dearest = total + cpu, max(dearest, cpu)
        if queue and not stop and time.time() - looked > 20:
            there = trainers()
            looked, most = time.time(), 1 if there else 2
            if there != said:
                said = there
                print(f"  {time.strftime('%H:%M:%S')} " + (f"another session trains ({', '.join(there)}): one at a time" if there else "nobody else trains: two at a time"), flush=True)
        if stop:
            queue = []
        elif queue and total + (1 + len(running)) * dearest > LIMIT:
            stop = f"{LIMIT:.0f} core-seconds would be crossed"
        elif queue and len(running) < min(most, len(CORES)):
            job, core = queue.pop(0), next(c for c in CORES if c not in running)
            out = open(part(job).with_suffix(".tmp"), "w", newline="")
            p = subprocess.Popen(command(job, fresh=True), stdout=out, stderr=subprocess.PIPE, text=True, creationflags=IDLE)
            pin(int(p._handle), core)
            running[core] = p, job, out
            continue
        time.sleep(0.01)
    left = sum(not part(j).exists() for j in wanted)
    print(f"{len(wanted) - left} of {len(wanted)} parts there, {total:.0f} core-seconds in all, {time.time() - begun:.0f} s" + (f": stopped, {stop}" if stop else ": all done" if not left else ""), flush=True)
    return not left


def whole(job):
    """Whether a part has every row, with finite numbers"""
    rows = [x.split(",") for x in part(job).read_text().splitlines()[1:]]
    wanted = 160 * 2 + 156 + 3 * (2 * 10 + 5 + 50) * 3                      # the trunk (its `begun` from pass 100), then three branches: two changes, a short and a long rest
    return len(rows) == wanted == len({tuple(x[:5]) for x in rows}) and all(-1e-15 < float(x[5]) < 2 for x in rows)


def forecast(left):
    x = [b for a, b in notes() if a.startswith("part ")]
    return np.mean(x) * left


def hashes():
    from chain import moves, write
    seen, files = {}, {}
    for d in range(1, FRESH[-1] + 1):                                       # 13 to 100 were never drawn, as far as I can see; looking costs nothing
        seen.setdefault(hashlib.sha256(moves(d).tobytes()).hexdigest(), []).append(d)
    for d in (*USED, *range(101, FRESH[-1] + 1)):
        p = HOME / "hash.tmp"
        write(p, moves(d), 2)
        files.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(), []).append(d)
        old = HOME.parent / "t49" / "trees" / f"chain-{d}-2.tree"
        assert not old.exists() or old.read_bytes() == p.read_bytes(), d
        p.unlink()
    twice = [x for x in (*seen.values(), *files.values()) if len(x) > 1]
    alike(moves)
    print(f"{len(seen)} different payoff rules among draws 1 to {FRESH[-1]}, {len(files)} different two-stage files among 1 to 12 and 101 to {FRESH[-1]}; the same twice: {twice or 'none'}")
    trees = [int(m[1]) for p in HOME.parent.glob("t*/**/chain-*.tree") if "t57" not in p.parts and (m := re.match(r"chain-(\d+)-", p.name))]
    print(f"stored chain trees of other topics: {len(trees)}, of these with draws {FRESH[0]} to {FRESH[-1]}: {sum(d in FRESH for d in trees)}")
    for p in sorted(RESULTS.glob("t*.csv*")):
        if p.name.startswith("t57"):
            continue
        try:
            if "draw" not in (h := pd.read_csv(p, nrows=0, comment="#").columns):
                continue
            x = pd.read_csv(p, comment="#", usecols=lambda c: c in ("draw", "family"), low_memory=False)
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
            print(f"  {p.name}: can't be read ({e})")
            continue
        x = x[x.family == "chain"] if "family" in h else x
        hit = pd.to_numeric(x.draw, errors="coerce").between(FRESH[0], FRESH[-1]).sum()
        print(f"  {p.name}: {x.draw.nunique()} draws, rows with one of ours: {hit}")
    assert not twice


def ends(R):
    """The 64 payoffs of the two-stage game"""
    s = (R[:, :, :, :, None, None] + R[:, :, None, None, :, :]).ravel()
    return np.array([math.erf(x / (0.85 * 2)) for x in s])


def unnumbered(x):
    """Payoffs in order of size, or those of the game with the players' sides swapped, whichever comes first: the same however types, choices and players are numbered"""
    a, b = np.sort(x.ravel()), np.sort(-x.ravel())
    return a if tuple(a) < tuple(b) else b


def alike(moves):
    """Games that differ by numbering only have the same payoffs in order of size. So the closest two games of all, at any length (the 16 moves) and at two stages (the 64 ends)"""
    draws = [*USED, *range(101, FRESH[-1] + 1)]
    for what, of, wanted in (("moves", lambda d: moves(d), 16), ("ends", lambda d: ends(moves(d)), 64)):
        x = np.array([unnumbered(of(d)) for d in draws])
        assert x.shape == (len(draws), wanted)
        gap = np.abs(x[:, None] - x[None]).max(2)                           # the largest difference between two games' ordered payoffs
        np.fill_diagonal(gap, np.inf)
        ours = np.array([d in FRESH for d in draws])
        i, j = np.unravel_index(gap[ours].argmin(), gap[ours].shape)
        print(f"  {what} in order of size, whatever the numbering: the closest game to one of ours is draw {draws[j]} to draw {FRESH[i]}, largest difference {gap[ours].min():.4f} (all used draws among themselves: {gap[~ours][:, ~ours].min():.4f})")
        assert gap[ours].min() > 1e-6
    # the check must find what it is for: one of ours with types and choices renumbered and the players swapped
    R = moves(FRESH[0])
    other = -R[::-1, :, :, ::-1].transpose(1, 0, 3, 2)
    assert not np.allclose(R, other) and np.abs(unnumbered(ends(R)) - unnumbered(ends(other))).max() < 1e-12


def must_mix():
    """Topic 49's traits of the fresh games, with its own code; only the folder and the tree files are ours"""
    import t49_traits as M
    M.T.HOME, M.T.tree = HOME, lambda draw, stages, fresh: tree(draw, fresh)    # before anything is written: nothing goes into topic 49's folder
    rows, cpu = [], 0.0
    for d in FRESH:
        row, c = M.traits(d, True)
        rows.append(row)
        cpu += c
    x = pd.DataFrame(rows)
    x.to_csv(RESULTS / "t57-traits.csv", index=False)
    note("equilibria", cpu)
    print(f"{len(x)} games, {(x.mix_reached > 0).sum()} of them must mix; largest NashConv of a solution {x.nash_conv.max():.1e}, {(x.nash_conv > 1e-12).sum()} above 1e-12: draws {list(x.draw[x.nash_conv > 1e-12])}")


# ---------------------------------------------------------------- analysis


def load(folder=HOME / "parts", draws=FRESH, seeds=SEEDS):
    out = []
    for pull in PULLS:
        for d in draws:
            for s in seeds:
                x = pd.read_csv(folder / f"{pull}-{d}-{s}.csv", float_precision="round_trip")
                out.append(x.assign(pull=pull, draw=d, seed=s))
    return pd.concat(out, ignore_index=True)


def medians(d):
    """{(policy, pull, read, branch): the medians of the five readings, rows draws, columns seeds}"""
    out = {}
    for read, (after, passes) in READ.items():
        x = d[(d.part == "rest") & (d.after == after) & d["pass"].isin(passes)]
        m = x.groupby(["policy", "pull", "branch", "draw", "seed"]).value.agg(["median", "size"])
        assert (m["size"] == 5).all()
        for (policy, pull, branch), y in m["median"].groupby(level=[0, 1, 2]):
            out[policy, pull, read, branch] = y.droplevel([0, 1, 2]).unstack("seed").sort_index()
    return out


class Effects:
    """Effects on some of the draws. Every number is a vector: first the value itself, then those of the 10,000 redrawings"""

    def __init__(self, cells, draws=None):
        self.cells = cells
        self.draws = list(next(iter(cells.values())).index if draws is None else draws)
        n = len(self.draws)
        i = np.random.default_rng(57).integers(n, size=(10_000, n))
        self.w = np.vstack([np.ones(n), *(np.bincount(x, minlength=n)[None] for x in i)]) / n

    def errors(self, *key):
        return self.cells[key].loc[self.draws].mean(axis=1).to_numpy()

    def mean(self, *key):
        return self.w @ self.errors(*key)

    def effect(self, policy, pull, read, branch, kind="means"):
        if kind == "means":
            return self.mean(policy, pull, read, branch) / self.mean(policy, pull, read, "keep")
        if kind == "added":
            return self.mean(policy, pull, read, branch) - self.mean(policy, pull, read, "keep")
        a, b = (np.log(np.maximum(self.cells[policy, pull, read, x].loc[self.draws].to_numpy(), 1e-17)).mean(axis=1) for x in (branch, "keep"))
        return np.exp(self.w @ (a - b))

    def predictions(self, policy="begun", kind="means"):
        e = lambda *x: self.effect(policy, *x, kind)                         # noqa: E731
        return {"P1": e(0.027, "800", "ease") / e(0.1, "800", "ease"),
                "P2": e(0.045, "3200", "tighten"),
                "P3 early": e(0.045, "3200 early", "ease") / e(0.045, "800", "ease"),
                "P3": e(0.045, "3200", "ease") / e(0.045, "800", "ease")}


# What the plan and amendments 10 and 12 fix: the line of "holds", the line of "against", and whether large values hold
LINES = {"P1": (1.3, 1.1, True), "P2": (0.8, 0.95, False)}
CELLS = {"P1": [("begun", p, "800", b) for p in (0.027, 0.1) for b in ("ease", "keep")], "P2": [("begun", 0.045, "3200", b) for b in ("tighten", "keep")]}


def band(v):
    return float(v[0]), *map(float, np.quantile(v[1:], (.05, .95)))


def verdict(which, b):
    """holds: at its line or beyond, and the band on that side of 1. against: at its line or beyond, and the band short of the line of `holds`"""
    (x, low, high), (yes, no, up) = b, LINES[which]
    if x >= yes and low > 1 if up else x <= yes and high < 1:
        return "holds"
    if x <= no and high < yes if up else x >= no and low > yes:
        return "against"
    return "undecided"


def near(which, b):
    """What lies within 5% of a line that it could cross"""
    (x, low, high), (yes, no, up) = b, LINES[which]
    pairs = [("the value", x, yes), ("the value", x, no), ("the band's end", low if up else high, 1), ("the band's end", high if up else low, yes)]
    return [f"{a} {v:.3f} is near {line}" for a, v, line in pairs if abs(v / line - 1) < 0.05]


def side(which, x):
    """On which side of the lines a value is"""
    yes, no, up = LINES[which]
    return "at the line of \"holds\" or beyond" if (x >= yes if up else x <= yes) else "at the line of \"against\" or beyond" if (x <= no if up else x >= no) else "between the lines"


def largest(x, n=5):
    """How much of a sum its N largest make up"""
    x = np.sort(np.asarray(x))
    return x[-n:].sum() / x.sum()


def without_largest(cells, which, draws, n=5):
    """The draws without the N that weigh most in a prediction: errors over their cell's mean, summed over its cells"""
    x = sum((y := cells[c].loc[list(draws)].mean(axis=1)) / y.mean() for c in CELLS[which])
    return [d for d in draws if d not in set(x.nlargest(n).index)], sorted(x.nlargest(n).index)


def curve(d, mix):
    """The mean error over the draws at every reading"""
    k = ["pull", "after", "part", "branch", "policy", "pass"]
    return pd.DataFrame({"mean": d.groupby(k).value.mean(), "mean_must_mix": d[d.draw.isin(mix)].groupby(k).value.mean()}).reset_index()


def f(b, digits=2):
    return "{:.{d}f} ({:.{d}f} to {:.{d}f})".format(*b, d=digits)


def picture(c, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    ink, soft, grid = "#191919", "#666666", "#e4e4e4"
    look = {"keep": ("#257de0", "-", "keep the pull"), "ease": ("#f47230", (0, (5, 2)), "ease it to a fifth"), "tighten": ("#00b894", (0, (1.5, 1.3)), "tighten it four times")}
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "text.color": ink, "axes.labelcolor": soft, "xtick.color": soft, "ytick.color": soft})
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), sharex="row", sharey=True, facecolor="white")
    c = c[c.policy == "begun"]
    for row, (after, rest) in zip(axes, ((800, 100), (3200, 1000))):
        for ax, pull in zip(row, PULLS):
            y0 = c[(c.after == 0) & (c.pull == pull) & (c["pass"] == after)]["mean"].iloc[0]
            for b, (color, dash, _) in look.items():
                x = c[(c.after == after) & (c.pull == pull) & (c.branch == b)]
                t = [0, *x["pass"][x.part == "change"], *(200 + x["pass"][x.part == "rest"])]
                y = [y0, *x["mean"][x.part == "change"], *x["mean"][x.part == "rest"]]
                o = np.argsort(t, kind="stable")
                ax.plot(np.array(t)[o], 100 * np.array(y)[o], color=color, ls=dash, lw=2)
            ax.axvspan(200 + rest - 80, 200 + rest, color="#f1f1f1", lw=0, zorder=0)
            ax.axvline(200, color="#b5b5b5", lw=1, zorder=1)
            ax.set_yscale("log")
            ax.set_xlim(0, 200 + rest)
            ax.grid(axis="y", which="both", color=grid, lw=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, which="both")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%" if f"{v:e}"[0] in "25" else ""))
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color("#b5b5b5")
            ax.set_title(f"Pull {pull}, after {after:,} passes", loc="left", fontsize=10.5, color=ink)
        row[0].set_ylabel("Mean error, % of the payoff range")
    for ax in axes[1]:
        ax.set_xlabel("Passes after the branching")
    fig.legend(handles=[plt.Line2D([], [], color=a, ls=b, lw=2, label=n) for a, b, n in look.values()], loc="upper left", bbox_to_anchor=(0.055, 0.935), ncol=3, frameon=False, handlelength=3)
    fig.suptitle("Ease, keep or tighten the pull: mean error of the averaged policy over 80 games", x=0.062, y=0.98, ha="left", fontsize=13)
    fig.text(0.062, 0.012, "The pull changes until pass 200 (grey line); there each branch starts again from its own average. Grey area: the readings that are judged.", color=soft, fontsize=9)
    fig.tight_layout(rect=(0.01, 0.035, 1, 0.905))
    fig.savefig(path, dpi=130, facecolor="white")


def analyse(d, mix, draws=FRESH):
    """All numbers of the topic: {name: table}, {prediction: ...}"""
    cells, draws = medians(d), list(draws)
    groups = {"all": draws, "must mix": [x for x in draws if x in mix], "needn't mix": [x for x in draws if x not in mix]}
    who = {g: Effects(cells, x) for g, x in groups.items() if len(x) > 1}
    rows = []
    for g, e in who.items():
        for policy in POLICIES:
            for pull in PULLS:
                for read in READ:
                    for b in BRANCHES[1:]:
                        for kind in ("means", "geometric", "added"):
                            rows.append((g, len(e.draws), policy, pull, read, b, kind, *band(e.effect(policy, pull, read, b, kind))))
    effects = pd.DataFrame(rows, columns=["games", "draws", "policy", "pull", "read", "branch", "kind", "value", "low", "high"])
    level = pd.DataFrame([(g, *k, *band(e.mean(*k)), largest(e.errors(*k))) for g, e in who.items() for k in cells], columns=["games", *KEYS, "mean", "low", "high", "five_largest"])
    p = []
    for g, e in who.items():
        for policy in POLICIES:
            for kind in ("means", "geometric"):
                p += [(q, g, len(e.draws), policy, kind, *band(v)) for q, v in e.predictions(policy, kind).items()]
    dropped = {}
    for q in LINES:
        keep, dropped[q] = without_largest(cells, q, draws)
        p.append((q, "without the five largest", len(keep), "begun", "means", *band(Effects(cells, keep).predictions()[q])))
    predictions = pd.DataFrame(p, columns=["prediction", "games", "draws", "policy", "kind", "value", "low", "high"])
    judged = {q: next(x for x in p if x[0] == q and x[1:5] == ("all", len(draws), "begun", "means"))[5:] for q in LINES}
    other = {q: next(x for x in p if x[0] == q and x[1:5] == ("all", len(draws), "begun", "geometric"))[5:] for q in LINES}
    verdicts = {q: dict(value=b[0], low=b[1], high=b[2], verdict=verdict(q, b), near=near(q, b), geometric=other[q], same_side=side(q, b[0]) == side(q, other[q][0]), without=[int(x) for x in dropped[q]]) for q, b in judged.items()}
    return dict(cells=cells, effects=effects, level=level, predictions=predictions, verdicts=verdicts, groups=groups, floor=sum(int((x < 1e-17).to_numpy().sum()) for x in cells.values()))


def text(r, c, cost):
    """results/t57-tables.md"""
    e, p, v, l = r["effects"], r["predictions"], r["verdicts"], r["level"]
    n = {g: len(x) for g, x in r["groups"].items()}

    def get(x, **k):
        for a, b in k.items():
            x = x[x[a] == b]
        assert len(x) == 1, k
        return x.iloc[0][["value", "low", "high"]].tolist()
    effect = lambda **k: f(get(e, **(dict(games="all", policy="begun", kind="means") | k)))      # noqa: E731
    guess = lambda q, **k: f(get(p, prediction=q, **(dict(games="all", policy="begun", kind="means") | k)))      # noqa: E731
    mean = lambda **k: l[np.logical_and.reduce([l[a] == b for a, b in (dict(games="all", policy="begun") | k).items()])].iloc[0]      # noqa: E731
    told = lambda q: f"**{v[q]['verdict']}**" + ("" if v[q]["same_side"] else f". **The two means are on different sides of a line:** by the ratio of mean errors {side(q, v[q]['value'])}, by the geometric mean {side(q, v[q]['geometric'][0])}")      # noqa: E731
    when = {"800": "800, read after 100", "3200 early": "3,200, read after 100", "3200": "3,200, read after 1,000"}
    out = ["# Topic 57: ease, keep or tighten the pull at the end of training, in tables", "",
           "Made by `python experiments/t57_pull.py tables`; the words are explained at the top of that script, the plan is topic 57 in claude-scratch. Games: draws 311 to 390 of topic 44's chain games, two stages. "
           "Step 3.7, 100 traversals a pass, 5% uniform play in the copy, two seeds.", "",
           "*Error:* NashConv over the payoff range, median of five readings, mean of both seeds. *Effect:* the mean error of a branch over the 80 games, divided by the mean error with the pull kept. "
           "Above 1 the change hurts. In brackets the 90% band over the games. `ease`: the pull goes to a fifth, `tighten`: to four times.", "",
           "## The predictions", "", "The ratio of mean errors decides. The geometric mean of the games' own ratios stands beside it.", "",
           "| | What | Holds | Against | Ratio of mean errors | Geometric mean | Verdict | Near a line |", "|---|---|---|---|---|---|---|---|",
           f"| **P1** | Trunk 800: `ease` at 0.027 over `ease` at 0.1 | at least 1.3 | at most 1.1 | {guess('P1')} | {guess('P1', kind='geometric')} | {told('P1')} | {'; '.join(v['P1']['near']) or 'no'} |",
           f"| **P2** | Trunk 3,200, pull 0.045, after 1,000 passes: `tighten` | at most 0.8 | at least 0.95 | {guess('P2')} | {guess('P2', kind='geometric')} | {told('P2')} | {'; '.join(v['P2']['near']) or 'no'} |",
           f"| **P3** | Pull 0.045, `ease`: trunk 3,200 over trunk 800, both read after 100 passes | no line | | {guess('P3 early')} | {guess('P3 early', kind='geometric')} | | |",
           f"| | the same, the long one read after 1,000 | no line | | {guess('P3')} | {guess('P3', kind='geometric')} | | |", "",
           "\"Holds\" also needs a band without 1, \"against\" a band without the line of \"holds\".", "",
           "The same comparisons, measured otherwise (no verdicts):", "",
           "| | P1 | P2 | P3, both after 100 | P3, long after 1,000 |", "|---|---|---|---|---|"]
    line = lambda label, **k: out.append(f"| {label} | " + " | ".join(guess(q, **k) for q in ("P1", "P2", "P3 early", "P3")) + " |")      # noqa: E731
    line("**As judged**")
    line("Averages that begin empty", policy="empty")
    line("Last policy instead of the average", policy="last")
    line("Geometric mean of the games' ratios", kind="geometric")
    line("Geometric mean, averages that begin empty", kind="geometric", policy="empty")
    line(f"Only the {n['must mix']} games that must mix", games="must mix")
    line(f"Only the {len(FRESH) - n['must mix']} games that needn't mix", games="needn't mix")
    out.append("| Without the five games that weigh most | " + " | ".join(guess(q, games="without the five largest") for q in LINES) + " | | |")
    out += ["", f"Left out in the last row: draws {', '.join(map(str, v['P1']['without']))} for P1, {', '.join(map(str, v['P2']['without']))} for P2 (errors over their cell's mean, summed over the cells of the prediction).", "",
            "## Effects for every pull and trunk", "", "\"Begun\": the average begins as the policy its part starts from (judged). \"Empty\": it begins with nothing, as in topic 49. Same runs.", "",
            "| Trunk | Pull | Error kept, % of the range | `ease`, begun | `ease`, empty | `tighten`, begun | `tighten`, empty |", "|---|---|---|---|---|---|---|"]
    for read in READ:
        for pull in PULLS:
            out.append(f"| {when[read]} | {pull} | {100 * mean(pull=pull, read=read, branch='keep')['mean']:.4f} | " + " | ".join(effect(pull=pull, read=read, branch=b, policy=q) for b in BRANCHES[1:] for q in ("begun", "empty")) + " |")
    for title, k in (("Games that must mix, averages begun", dict(games="must mix")), ("Games that needn't mix, averages begun", dict(games="needn't mix")), ("Last policy, all games", dict(policy="last"))):
        out += ["", f"### {title}", "", "| Trunk | Pull | Error kept, % of the range | `ease` | `tighten` |", "|---|---|---|---|---|"]
        out += [f"| {when[read]} | {pull} | {100 * mean(pull=pull, read=read, branch='keep', **k)['mean']:.4f} | " + " | ".join(effect(pull=pull, read=read, branch=b, **k) for b in BRANCHES[1:]) + " |" for read in READ for pull in PULLS]
    out += ["", "### Geometric means and added error, all games, averages begun", "", "Added: mean error of the branch less that of `keep`, in hundredths of a percent of the payoff range.", "",
            "| Trunk | Pull | `ease`, geometric | `tighten`, geometric | `ease`, added | `tighten`, added |", "|---|---|---|---|---|---|"]
    for read in READ:
        for pull in PULLS:
            g = [effect(pull=pull, read=read, branch=b, kind="geometric") for b in BRANCHES[1:]]
            a = [f([1e4 * x for x in get(e, games="all", policy="begun", kind="added", pull=pull, read=read, branch=b)]) for b in BRANCHES[1:]]
            out.append(f"| {when[read]} | {pull} | " + " | ".join(g + a) + " |")
    out += ["", "## Mean errors, and how much the five largest games make of them", "", "Averages begun, all games, % of the payoff range. In brackets the share of the sum that a cell's own five largest games make up (of 80, so 6% if all were alike).", "",
            "| Trunk | Pull | `keep` | `ease` | `tighten` |", "|---|---|---|---|---|"]
    for read in READ:
        for pull in PULLS:
            m = [mean(pull=pull, read=read, branch=b) for b in BRANCHES]
            out.append(f"| {when[read]} | {pull} | " + " | ".join(f"{100 * x['mean']:.4f} ({x.five_largest:.0%})" for x in m) + " |")
    out += ["", "## The curve", "", "Mean error by pass, averages begun, % of the payoff range. The pull changes until pass 200, then the branch starts again from its own average. Everything is in `t57-curve.csv`, the picture is `t57-curve.png`.", ""]
    c = c[c.policy == "begun"]
    for after, marks in ((800, (0, 100, 200, 220, 260, 300)), (3200, (0, 100, 200, 220, 300, 400, 600, 800, 1000, 1200))):
        out += [f"Trunk {after:,}:", "", "| Pull | Branch | " + " | ".join(f"{t:,}" for t in marks) + " |", "|---|---|" + "---|" * len(marks)]
        for pull in PULLS:
            for b in BRANCHES:
                x = c[(c.pull == pull) & (c.after == after) & (c.branch == b)].set_index(["part", "pass"])["mean"]
                zero = c[(c.pull == pull) & (c.after == 0) & (c["pass"] == after)]["mean"].iloc[0]
                out.append(f"| {pull} | `{b}` | " + " | ".join(f"{100 * (zero if t == 0 else x['change', t] if t <= 200 else x['rest', t - 200]):.4f}" for t in marks) + " |")
        out.append("")
    out += ["The trunks alone:", "", "| Pull | " + " | ".join(f"{t:,}" for t in (100, 200, 400, 800, 1600, 3200)) + " |", "|---|" + "---|" * 6]
    for pull in PULLS:
        x = c[(c.pull == pull) & (c.after == 0)].set_index("pass")["mean"]
        out.append(f"| {pull} | " + " | ".join(f"{100 * x[t]:.4f}" for t in (100, 200, 400, 800, 1600, 3200)) + " |")
    out += ["", "## Choices the plan left open", "", "Made before any run and agreed with the coordinating session.", "",
            "1. *Without the five largest games:* the five that weigh most in that prediction. A game's errors are divided by their cell's mean and summed over the prediction's cells, four for P1 and two for P2. The shares above are each cell's own five largest.",
            "2. *Geometric mean:* the two seeds are averaged in logarithms, as in topic 49. The ratio of mean errors takes the mean of the two seeds' errors.",
            "3. *Bands on the right side:* \"holds\" needs the whole band above 1 in P1 and below 1 in P2, \"against\" a band wholly short of the line of \"holds\".",
            "4. *Near a line:* the value, or the band's end that decides, is within 5% of it.",
            "5. *The empty average of the trunk* begins in pass 1, as in topic 49. It is only read."]
    out += ["", f"*Cost:* {cost / 3600:.3f} core-hours so far. Errors below 1e-17 that the geometric mean raised to it: {r['floor']}."]
    return "\n".join(out) + "\n"


def tables():
    assert all(map(whole, jobs())), "a part isn't whole"
    d = load()
    t = pd.read_csv(RESULTS / "t57-traits.csv")
    assert list(t.draw) == list(FRESH)
    mix = set(t.draw[t.mix_reached > 0])
    r, c = analyse(d, mix), curve(d, mix)
    short = d[(d.part == "rest") & np.logical_or.reduce([(d.after == a) & d["pass"].isin(list(p)) for a, p in READ.values()])]
    short = short[["pull", "draw", "seed", "after", "branch", "pass", "policy", "value"]]
    short.to_csv(RESULTS / "t57-readings.csv.gz", index=False, float_format="%.9g", compression=dict(method="gzip", mtime=0))
    x = pd.concat([y.rename(columns={1: "seed_1", 2: "seed_2"}).assign(error=y.mean(axis=1), **dict(zip(KEYS, k))) for k, y in r["cells"].items()]).reset_index()
    x[[*KEYS, "draw", "error", "seed_1", "seed_2"]].to_csv(RESULTS / "t57-errors.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    for name_, y in (("effects", r["effects"]), ("levels", r["level"]), ("predictions", r["predictions"]), ("curve", c)):
        y.to_csv(RESULTS / f"t57-{name_}.csv", index=False)
    (RESULTS / "t57-verdicts.json").write_text(json.dumps(r["verdicts"], indent=1) + "\n")
    picture(c, RESULTS / "t57-curve.png")
    (RESULTS / "t57-tables.md").write_text(text(r, c, spent() + time.process_time()), encoding="utf-8", newline="\n")
    print(json.dumps(r["verdicts"], indent=1))


def main():
    what, fresh = sys.argv[1] if len(sys.argv) > 1 else "", "--fresh" in sys.argv[2:]
    if what in ("hashes", "time", "run", "traits") and not fresh:
        raise SystemExit("fresh draws: refused without --fresh")
    HOME.mkdir(exist_ok=True)
    if what in ("time", "run"):
        only = open(HOME / "lock", "w")
        try:
            msvcrt.locking(only.fileno(), msvcrt.LK_NBLCK, 1)              # one driver at a time; free again when it ends
        except OSError:
            raise SystemExit("another call of this driver is running") from None
    if what == "hashes":
        hashes()
    elif what == "time":
        if run(jobs(FRESH[:1])):
            for j in jobs(FRESH[:1]):
                print(f"  {name(j)}: {dict(notes())['part ' + name(j)]:.3f} core-seconds, {'whole' if whole(j) else 'NOT WHOLE'}")
            left = sum(not part(j).exists() for j in jobs())
            print(f"the other {left} parts: {forecast(left):.0f} core-seconds; in all {(spent() + forecast(left)) / 3600:.3f} core-hours of {LIMIT / 3600:g}" + ("" if spent() + forecast(left) < LIMIT else ": TOO MUCH, STOP"))
    elif what == "run":
        if not part(jobs()[0]).exists():
            raise SystemExit("`time` comes first")
        if run(jobs()):
            assert all(map(whole, jobs()))
            print("every part is whole")
    elif what == "traits":
        must_mix()
    elif what == "tables":
        tables()
    elif what == "status":
        print(f"{sum(part(j).exists() for j in jobs())} of {len(jobs())} parts, {spent():.0f} core-seconds")
    else:
        raise SystemExit(__doc__)
    note(f"driver {what}", time.process_time())


if __name__ == "__main__":
    idle()
    main()
