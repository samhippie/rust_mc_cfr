"""Topic 05's follow-ups: is relevant hidden information the source of difficulty?

    python experiments/f05_hidden.py p4 [JOBS]        follow-up 1: P4's pairs on rounding copies, pdcfr+ and UCF
    python experiments/f05_hidden.py split [JOBS]     follow-up 3: payoff-irrelevant splits against the ladders (sampled)
    python experiments/f05_hidden.py stalled [JOBS]   follow-up 4: ladders on stalled bases, pdcfr+ and UCF on copies
    python experiments/f05_hidden.py glp [JOBS]       follow-up 4: G_min at the root of every new ladder level (LPs)
    python experiments/f05_hidden.py dial [JOBS]      follow-up 5: the precision dial (the poker hint options)
    python experiments/f05_hidden.py endgame [JOBS]   follow-up 2: e10 with the hidden team made public (pokesim)

Everything runs at below-normal priority, at most JOBS (default 8) single-thread processes,
fewer when the machine is busy (the load is read once per stage: 70% of 32 threads less the
others'). `lab run --jobs 1` per process; parts go to F:/claude-hdd-scratch/rust_mc_cfr-lab/f05/
and are merged into results/f05-*.csv. The lab binary is F05_LAB (default target-alt2's lab).
NashConv is scored with the precise evaluator (the default since 1442c82; column nc_mode).

Rounding copies (README "Rounding copies"): the game with every payoff scaled by K, K = 1,
1 +- 1e-10 and 1 +- 2e-10 (`+scale:K`, exact in real arithmetic for every rule here: see
experiments/rep_shift.py), five copies for pdcfr+ and for UCF (the README asks for 2 and 5).
UCF is rep_shift.RULES["ucf"]: pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001 with
R/sparse's restarts (`--pace-cap 100:0.001` in the crate).

p4 (follow-up 1): topic 05's P4 games (experiments/t05_hidden.py p4_games: the 136's duels and
Goofspiels with info=winners, plus goofspiel:4:info=winners) and their revealed versions
(GAME+refine:1:0:all+refine:2:0:past), pdcfr+ and UCF at 5,000 iterations, five copies each.
-> results/f05-p4.csv

split (follow-up 3): the sampled default (E5: dcfr:2:0.5:1/predict, os:0.6/predict, batch
1,000, 10^8 nodes) at seeds 1-32 on topic 05's ladder levels 0 to the last mixed one (poker,
dice, Goofspiel and duel instances; signal turns pure at level 1) and on matched controls:
the level-0 game with a payoff-irrelevant split, `blind:K` (a root chance node of K equal
outcomes no one sees) shown to a player by `refine:P:WHEN:c1`. One blind node per player the
ladder step shows something to, at the WHEN where the step first shows something (CONTROLS),
with K chosen so that the player's infoset count is closest to the level's (count with K =
count0 + (K - 1) x the infosets the split reaches, measured at K = 2). -> results/f05-split.csv
(runs) and results/f05-split-games.csv (the controls, their K and infoset counts).

stalled (follow-up 4): ladders built as topic 05's (POKER steps, the duel steps) on E11's
stalled games, chosen on half A of the 136 before any run: leduc:bets=2-2 (named by the
follow-up), signal:seed=48 (the stalled half-A signal game in the 136 with the largest
pdcfr+ NashConv at 5,000 in E9), duel:seed=55 (the same rule among the half-A duels with
private state whose see=1 version differs, i.e. hidden types and see=0) and
leduc+noise:0.1:953+skew:2:122 (the same rule among the transformed games). A replicate set:
duel:seed=10 (the runner-up duel) and topic 05's five ladders whose bases are stalled
(leduc, leduc:cap=1, duel:seed=57, duel:seed=4, goofspiel:4:info=winners+drop:0.25:997).
pdcfr+ and UCF at 5,000 on five copies, and plain cfr once (E4's purity test: its last
iterate below 1e-12 of the range). -> results/f05-stalled.csv

glp: G_min at the root (WHAT = all, WHEN = 0) for both players at every level of the new
ladders, with topic 04's code (t04_reveal.Original.refine; the interior equilibrium is skipped,
as t05_hidden.gcheck does). Perfect-information levels have G = 0. -> results/f05-glp.csv

dial (follow-up 5): the poker family's hint options (src/lab/games/poker.rs): `hint2=A` gives
P2 a signal of P1's rank right after the deal, right with probability A (each other rank
(1-A)/(ranks-1)); `hint1=A` P1 one of P2's. Two dials on Leduc (`leduc:` with the poker
family's rules): P2 only (hint2=A), and both (hint1=A:hint2=A); A from 1/3 (says nothing)
to 1. The same on signal:seed=48 (A = 1/r + t (1 - 1/r), the same informativeness t).
pdcfr+ and UCF on five copies, plain cfr once, 5,000 iterations. -> results/f05-dial.csv

endgame (follow-up 2): pokesim's e10 with Swampert's fourth move (the only hidden part of the
deal: Protect, Refresh or Ice Beam, pool weights 6:3:2) made public: three position texts with
the move shown (results/f05-endgames/e10-*.txt), each solved with pokesim-mccfr (repos/
pokesim-tabular, built against this worktree into target-f05) at E17's settings, 3,000 work,
2 threads (and 3 and 4 threads, meant as further draws; they turned out identical to 2 threads,
so pokesim's full-width pass doesn't depend on the thread count), and with plain pdcfr+; e10
itself at both rules as the baseline.
Logs in results/f05-endgames/; parsed into results/f05-endgames.csv.
"""

import ctypes
import importlib.util
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f05")
LAB = os.environ.get("F05_LAB", str(ROOT / "target-alt2" / "release" / "lab"))
POKESIM = os.environ.get("F05_POKESIM", "C:/Users/Sam/repos/pokesim-tabular/target-f05/x86_64-pc-windows-msvc/release/pokesim-mccfr.exe")
BELOW_NORMAL = 0x4000
STEPS = 5000
SAMPLED = "dcfr:2:0.5:1/predict"
TOUCHES = 100_000_000
SPLIT_SEEDS = "1-32"
SCALES = ("1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998")
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
RULES = {
    "pdcfr": "pdcfr+",
    "ucf": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001" + T,
    "cfr": "cfr",
}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_T05 = []


def t05():
    """experiments/t05_hidden.py, by its path (analysis/ has a module of the same name)"""
    if not _T05:
        _T05.append(_load("t05_experiment", ROOT / "experiments" / "t05_hidden.py"))
    return _T05[0]


def lower_priority():
    """experiments/t05_hidden.py's version (the handle typed as a pointer)"""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


def cpu_load():
    cmd = "(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 2 -MaxSamples 3).CounterSamples | % { $_.CookedValue }"
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.split()
    return sum(float(v) for v in out) / max(len(out), 1)


def jobs_allowed(asked, threads=1):
    """at most `asked` processes, fewer if the machine is busy: 70% of 32 threads less the others' load"""
    load = cpu_load()
    n = max(1, min(asked, int((70 - load) / (3.2 * threads))))
    print(f"  load {load:.0f}%: {n} processes", flush=True)
    return n


def safe(name):
    s = "".join(ch if ch.isalnum() else "_" for ch in name)
    return f"{s[:90]}-{zlib.crc32(name.encode()):08x}"


def game_string(game, scale):
    return game if scale == "1" else f"{game}+scale:{scale}"


def infoset_counts(game):
    """(P1 infosets, P2 infosets, nodes) of a game, from `lab export`'s tree file"""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tree.bin"
        r = subprocess.run([LAB, "export", game, str(path)], capture_output=True, text=True,
                           creationflags=BELOW_NORMAL if os.name == "nt" else 0)
        if r.returncode != 0:
            raise RuntimeError(f"lab export {game}: {r.stderr.strip()[:300]}")
        d = path.read_bytes()
    name_len, nodes, edges, infosets = struct.unpack_from("<4Q", d, 8)
    at = 40 + name_len + 17 * nodes + 12 * edges
    players = d[at:at + infosets]
    return players.count(0), players.count(1), nodes


# ---------------------------------------------------------------- running lab tasks


def full_task(task):
    """(stage, game, rule key, scale, steps): one `lab run --jobs 1` with full passes"""
    stage, game, rule_key, scale, steps = task
    parts = SCRATCH / "parts" / stage
    out = parts / f"{rule_key}-{scale}-{safe(game)}.csv"
    if out.exists():
        return task, 0.0
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    t0 = time.time()
    subprocess.run([LAB, "run", "--jobs", "1", "--games", game_string(game, scale), "--algos", RULES[rule_key], "--est", "full",
                    "--steps", str(steps), "--points", "2", "--out", str(tmp)], check=True, stdout=subprocess.DEVNULL,
                   cwd=ROOT, creationflags=BELOW_NORMAL if os.name == "nt" else 0)
    wall = time.time() - t0
    d = pd.read_csv(tmp)
    d = d[d.steps <= steps + 5]
    d = d.loc[[d.steps.idxmax()]]
    d.assign(game=game, scale=scale, rule_key=rule_key, wall=wall).to_csv(out, index=False, float_format="%.17g")
    tmp.unlink()
    return task, wall


def sampled_task(task):
    """(stage, game, seeds): the sampled default, every seed's last checkpoint"""
    stage, game, seeds = task
    parts = SCRATCH / "parts" / stage
    out = parts / f"sampled-{seeds}-{safe(game)}.csv"
    if out.exists():
        return task, 0.0
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    t0 = time.time()
    subprocess.run([LAB, "run", "--jobs", "1", "--games", game, "--algos", SAMPLED, "--est", "os/predict", "--batch", "1000",
                    "--seeds", seeds, "--touches", str(TOUCHES), "--points", "2", "--out", str(tmp)], check=True,
                   stdout=subprocess.DEVNULL, cwd=ROOT, creationflags=BELOW_NORMAL if os.name == "nt" else 0)
    wall = time.time() - t0
    d = pd.read_csv(tmp)
    d = d.loc[d.groupby("seed").touches.idxmax()]
    d.assign(game=game, wall=wall).to_csv(out, index=False, float_format="%.17g")
    tmp.unlink()
    return task, wall


def run_tasks(stage, tasks, fn, jobs):
    (SCRATCH / "parts" / stage).mkdir(parents=True, exist_ok=True)
    n = jobs_allowed(jobs)
    start = time.time()
    total = 0.0
    with Pool(n, initializer=lower_priority) as pool:
        for k, (task, wall) in enumerate(pool.imap_unordered(fn, tasks, chunksize=1)):
            total += wall
            if wall > 0 and (k % 20 == 0 or wall > 60):
                print(f"  {stage} {k + 1}/{len(tasks)}: {task[1:]} {wall:.1f}s", flush=True)
    print(f"{stage}: {len(tasks)} tasks, {total / 3600:.2f} process-hours new, {time.time() - start:.0f}s wall", flush=True)


def merge_full(stage, tasks, out):
    frames = []
    for stage_, game, rule_key, scale, steps in tasks:
        path = SCRATCH / "parts" / stage_ / f"{rule_key}-{scale}-{safe(game)}.csv"
        frames.append(pd.read_csv(path, dtype={"scale": str}))
    d = pd.concat(frames, ignore_index=True)
    d = d.drop(columns=["run_id"])
    d.to_csv(out, index=False, float_format="%.17g")
    print(f"wrote {out}: {len(d)} rows, {d.wall.sum() / 3600:.2f} process-hours", flush=True)
    return d


def merge_sampled(stage, tasks, out):
    frames = [pd.read_csv(SCRATCH / "parts" / s / f"sampled-{seeds}-{safe(g)}.csv") for s, g, seeds in tasks]
    d = pd.concat(frames, ignore_index=True).drop(columns=["run_id"])
    d.to_csv(out, index=False, float_format="%.17g")
    print(f"wrote {out}: {len(d)} rows, {d.groupby('game').wall.first().sum() / 3600:.2f} process-hours", flush=True)
    return d


# ---------------------------------------------------------------- follow-up 1: P4 on copies


def p4(jobs):
    games = t05().p4_games()
    versions = games + [t05().revealed(g) for g in games]
    tasks = [("p4", g, r, s, STEPS) for r in ("ucf", "pdcfr") for s in SCALES for g in versions]
    run_tasks("p4", tasks, full_task, jobs)
    merge_full("p4", tasks, RESULTS / "f05-p4.csv")


# ---------------------------------------------------------------- follow-up 3: irrelevant splits


# instance -> level -> [(player, WHEN)]: where each ladder step up to that level first shows the
# player something. Poker level 1 shows P2 the deal at its last decisions (e1), level 2 from its
# first (0). Dice: one die from the shown player's second decision (1), then from its first (0).
# Goofspiel level 1 is refine:2:0:past, which shows nothing at P2's first decision (no earlier
# round), so its split starts at P2's second decision (1). Duels: see=1 shows each player the
# other's past choices, nothing at its first decision (1 for both); level 2 adds P2 seeing the
# types from its first decision (0), level 3 P1 too.
_POKER = {1: [(2, "e1")], 2: [(2, "0")]}
_DUEL = {1: [(1, "1"), (2, "1")], 2: [(1, "1"), (2, "0")], 3: [(1, "0"), (2, "0")]}
CONTROLS = {
    "leduc": _POKER, "leduc:cap=1": _POKER,
    "ld-1-2": {1: [(1, "1")], 2: [(1, "0")]},
    "ld-2-1": {1: [(2, "1")], 2: [(2, "0")]},
    "goofspiel:4:info=winners": {1: [(2, "1")]},
    "goofspiel:4:info=winners+drop:0.25:997": {1: [(2, "1")]},
    "duel:seed=57": _DUEL, "duel:seed=4": _DUEL,
}


def control_game(base, splits):
    """base with one blind node per (player, WHEN, K), each shown to its player; a later blind
    node goes above the earlier ones, so each is c1 when its refine is applied"""
    g = base
    for player, when, k in splits:
        g += f"+blind:{k}+refine:{player}:{when}:c1"
    return g


def split_plan():
    """the ladder levels and controls, with K matched on each split player's infoset count"""
    lv = t05().levels()
    rows = []
    for inst, by_level in CONTROLS.items():
        games = lv[lv.instance == inst].sort_values("level").game.tolist()
        family = lv[lv.instance == inst].family.iloc[0]
        base = games[0]
        c0 = infoset_counts(base)
        rows.append({"family": family, "instance": inst, "level": 0, "kind": "ladder", "game": base, "p1": c0[0], "p2": c0[1]})
        for level, splits in by_level.items():
            target = infoset_counts(games[level])
            rows.append({"family": family, "instance": inst, "level": level, "kind": "ladder", "game": games[level],
                         "p1": target[0], "p2": target[1]})
            chosen = []
            for player, when in splits:
                p = player - 1
                reach = infoset_counts(control_game(base, [(player, when, 2)]))[p] - c0[p]
                k = int(np.clip(round((target[p] - c0[p]) / reach + 1), 2, 64)) if reach > 0 else 2
                chosen.append((player, when, k))
            g = control_game(base, chosen)
            c = infoset_counts(g)
            rows.append({"family": family, "instance": inst, "level": level, "kind": "control", "game": g, "p1": c[0], "p2": c[1],
                         "splits": ";".join(f"P{pl}@{w}x{k}" for pl, w, k in chosen)})
            print(f"  {inst} level {level}: target {target[:2]}, control {c[:2]} ({g})", flush=True)
    return pd.DataFrame(rows)


def split(jobs):
    plan_path = RESULTS / "f05-split-games.csv"
    if plan_path.exists():
        plan = pd.read_csv(plan_path)
    else:
        plan = split_plan()
        plan.to_csv(plan_path, index=False)
    games = list(dict.fromkeys(plan.game))
    tasks = [("split", g, SPLIT_SEEDS) for g in games]
    run_tasks("split", tasks, sampled_task, jobs)
    merge_sampled("split", tasks, RESULTS / "f05-split.csv")


# ---------------------------------------------------------------- follow-up 4: stalled ladders


def see0_duel(seed):
    """a duel whose corpus version has see=0: see=0, see=1, P2 sees the types, both do, P2 also
    sees P1's choice (perfect information); topic 05's duel ladder otherwise"""
    g = f"duel:seed={seed}"
    s1 = f"{g}:see=1"
    return [g, s1, f"{s1}+refine:2:0:chance", f"{s1}+refine:2:0:chance+refine:1:0:chance",
            f"{s1}+refine:1:0:chance+refine:2:0:all"]


def stalled_ladders():
    X = t05()
    new = {
        "leduc:bets=2-2": ("poker", X.chain("leduc:bets=2-2", X.POKER)),
        "signal:seed=48": ("signal", X.chain("signal:seed=48", X.POKER)),
        "duel:seed=55": ("duel", see0_duel(55)),
        "leduc+noise:0.1:953+skew:2:122": ("transformed", X.chain("leduc+noise:0.1:953+skew:2:122", X.POKER)),
    }
    old = {
        "duel:seed=10": ("duel", see0_duel(10)),
        "leduc": ("poker", X.LADDERS["poker"]["leduc"]),
        "leduc:cap=1": ("poker", X.LADDERS["poker"]["leduc:cap=1"]),
        "duel:seed=57": ("duel", X.LADDERS["duel"]["duel:seed=57"]),
        "duel:seed=4": ("duel", X.LADDERS["duel"]["duel:seed=4"]),
        "goofspiel:4:info=winners+drop:0.25:997": ("goofspiel", X.LADDERS["goofspiel"]["goofspiel:4:info=winners+drop:0.25:997"]),
    }
    rows = []
    for setname, ladders in (("new", new), ("replicate", old)):
        for inst, (family, games) in ladders.items():
            for level, g in enumerate(games):
                rows.append({"set": setname, "family": family, "instance": inst, "level": level, "game": g})
    return pd.DataFrame(rows)


def stalled(jobs):
    lad = stalled_ladders()
    lad.to_csv(RESULTS / "f05-stalled-ladders.csv", index=False)
    games = list(dict.fromkeys(lad.game))
    tasks = [("stalled", g, r, s, STEPS) for r in ("ucf", "pdcfr") for s in SCALES for g in games]
    tasks += [("stalled", g, "cfr", "1", STEPS) for g in games]
    run_tasks("stalled", tasks, full_task, jobs)
    merge_full("stalled", tasks, RESULTS / "f05-stalled.csv")


def g_level(game):
    t04 = t05().t04
    t01 = t04.t01
    t01.interior = lambda sf, p, value, x0, span: (x0, 0, 0)
    t0 = time.time()
    row = {"game": game}
    try:
        g = t04.Original(game, rough=False)
        row["range"] = g.span
        row["value"] = g.values[0] / g.span
        for p in (0, 1):
            r = g.refine(p, "0", "all")
            row[f"G_min_p{p + 1}"] = r.get("G_min")
            row[f"dv_p{p + 1}"] = r.get("dv")
    except Exception as e:  # noqa: BLE001
        row["error"] = repr(e)[:300]
    row["seconds"] = time.time() - t0
    return row


def glp(jobs):
    lad = stalled_ladders()
    lad = lad[lad.set == "new"]
    perfect = set(lad[lad.level == 4].game)
    games = [g for g in dict.fromkeys(lad.game) if g not in perfect]
    games += list(dict.fromkeys(stalled_ladders().query("instance == 'duel:seed=10' and level < 4").game))
    out = RESULTS / "f05-glp.csv"
    done = set(pd.read_csv(out).game) if out.exists() else set()
    todo = [g for g in games if g not in done]
    n = jobs_allowed(jobs)
    with Pool(n, initializer=lower_priority) as pool:
        for k, row in enumerate(pool.imap_unordered(g_level, todo, chunksize=1)):
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(f"  glp {k + 1}/{len(todo)}: {row['game']} {row['seconds']:.0f}s {row.get('error', '')}", flush=True)


# ---------------------------------------------------------------- follow-up 5: the precision dial


DIAL_T = (0.0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 0.925, 0.985, 0.9985, 1.0)


def mix(words):
    """src/lab/tree.rs `mix`"""
    m = (1 << 64) - 1
    h = 0x243F6A8885A308D3
    for w in words:
        h = ((h ^ w) + 0x9E3779B97F4A7C15) & m
        h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & m
        h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & m
        h ^= h >> 31
    return h


def signal_ranks(seed):
    """the signal generator's ranks (src/lab/games/poker.rs `generate`: 2 + draw(1, 4))"""
    return 2 + mix([seed, 1, 0x5167]) % 4


def dial_games():
    rows = []
    for base, ranks in (("leduc:", 3), ("signal:seed=48", signal_ranks(48))):
        # check: a hint that says nothing splits P2's infosets `ranks` ways
        sep = "" if base.endswith(":") else ":"
        p2 = infoset_counts(base)[1]
        assert infoset_counts(f"{base}{sep}hint2={1.0 / ranks:.10g}")[1] == ranks * p2, base
        rows.append({"base": base, "dial": "none", "t": np.nan, "A": np.nan, "ranks": ranks, "game": base})
        for t in DIAL_T:
            a = 1.0 / ranks + t * (1.0 - 1.0 / ranks)
            a_txt = f"{a:.10g}"
            rows.append({"base": base, "dial": "p2", "t": t, "A": a, "ranks": ranks, "game": f"{base}{sep}hint2={a_txt}"})
            rows.append({"base": base, "dial": "both", "t": t, "A": a, "ranks": ranks, "game": f"{base}{sep}hint1={a_txt}:hint2={a_txt}"})
    return pd.DataFrame(rows)


def dial(jobs):
    d = dial_games()
    d.to_csv(RESULTS / "f05-dial-games.csv", index=False)
    games = list(dict.fromkeys(d.game))
    tasks = [("dial", g, r, s, STEPS) for r in ("ucf", "pdcfr") for s in SCALES for g in games]
    tasks += [("dial", g, "cfr", "1", STEPS) for g in games]
    run_tasks("dial", tasks, full_task, jobs)
    merge_full("dial", tasks, RESULTS / "f05-dial.csv")


# ---------------------------------------------------------------- follow-up 2: e10's team made public


E10_P1 = "p1: *Gyarados 70% [Dragon Dance, Hydro Pump] +1atk +1spe; Jolteon 30% [Thunderbolt, Baton Pass]"
E10_P2 = "p2: *Zapdos 55% [Thunderbolt, Substitute, Baton Pass]; Swampert 50% [Earthquake, Hydro Pump, Toxic{}]"
# Swampert's sets in the pool with Earthquake, Hydro Pump and Toxic, by count (pokesim's
# presets::pool_candidates; the deal weights the team pairs by these counts)
E10_WORLDS = (("protect", "Protect", 6), ("refresh", "Refresh", 3), ("icebeam", "Ice Beam", 2))
E17 = ["--algorithm", "pdcfr+", "--restarts", "--gainp", "10:0.6", "--pace", "0.1:undo"]
PLAIN = ["--algorithm", "pdcfr+"]
ENDGAMES = RESULTS / "f05-endgames"


def endgame_runs():
    ENDGAMES.mkdir(parents=True, exist_ok=True)
    runs = []
    for key, move, _ in E10_WORLDS:
        path = ENDGAMES / f"e10-{key}.txt"
        path.write_text(f"turns 3\n{E10_P1}\n{E10_P2.format(', ' + move)}\n", encoding="utf-8")
        name = f"positions:{path}"
        runs += [(f"e10-{key}", name, "e17", 2), (f"e10-{key}", name, "plain", 2),
                 (f"e10-{key}", name, "e17", 3), (f"e10-{key}", name, "e17", 4)]
    runs += [("e10", "e10", "e17", 2), ("e10", "e10", "plain", 2)]
    return runs


def endgame_one(run):
    label, name, rule, threads = run
    log = ENDGAMES / f"{label}-{rule}-t{threads}.txt"
    if log.exists() and "peak memory" in log.read_text(errors="replace"):
        return run, 0.0
    args = [POKESIM, name, "--full-width", "--iterations", "3000", "--eval-every", "10", "--eval-growth", "1.4",
            "--threads", str(threads)] + (E17 if rule == "e17" else PLAIN)
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as f:
        f.write("args: " + " ".join(args[1:]) + "\n")
        f.flush()
        subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, cwd=ENDGAMES, creationflags=BELOW_NORMAL if os.name == "nt" else 0)
    return run, time.time() - t0


def parse_endgame(log):
    text = log.read_text(errors="replace")
    row = {"log": log.name}
    m = re.search(r"exact game value for P1 \(pokesim's solver\): ([-+0-9.e]+)", text)
    row["exact_value"] = float(m.group(1)) if m else np.nan
    m = re.search(r"tree of (\d+) nodes and (\d+) infosets", text)
    if m:
        row["nodes"], row["infosets"] = int(m.group(1)), int(m.group(2))
    lines = [ln for ln in text.splitlines() if re.match(r"^\d+, \d+, ", ln)]
    if lines:
        cols = [c.strip() for c in lines[-1].split(",")]
        row.update({"work": int(cols[0]), "iterations": int(cols[1]), "restarts": int(cols[2]), "train_seconds": float(cols[3]),
                    "wall_seconds": float(cols[4]), "nash_conv_best": float(cols[7]), "value_p1": float(cols[8])})
        best = [float(ln.split(",")[7]) for ln in lines]
        works = [int(ln.split(",")[0]) for ln in lines]
        for mark in (500, 1000, 2000):
            k = max([i for i, w in enumerate(works) if w <= mark], default=None)
            row[f"nc_at_{mark}"] = min(best[:k + 1]) if k is not None else np.nan
    m = re.search(r"peak memory: (\d+) MB working set", text)
    row["peak_mb"] = int(m.group(1)) if m else np.nan
    return row


def endgame(jobs):
    runs = endgame_runs()
    # the slow e10 runs first
    runs.sort(key=lambda r: (r[0] != "e10", -r[3]))
    # two at a time: at most 8 threads (a run uses 2 to 4)
    n = min(2, jobs_allowed(max(1, jobs // 2), threads=4))
    start = time.time()
    with Pool(n, initializer=lower_priority) as pool:
        for run, wall in pool.imap_unordered(endgame_one, runs, chunksize=1):
            print(f"  endgame {run[0]} {run[2]} t{run[3]}: {wall:.0f}s", flush=True)
    rows = []
    for label, name, rule, threads in runs:
        r = parse_endgame(ENDGAMES / f"{label}-{rule}-t{threads}.txt")
        r.update({"label": label, "rule": rule, "threads": threads})
        rows.append(r)
    d = pd.DataFrame(rows)
    weights = {f"e10-{k}": w for k, _, w in E10_WORLDS}
    d["weight"] = d.label.map(weights)
    d.to_csv(RESULTS / "f05-endgames.csv", index=False, float_format="%.10g")
    print(d.to_string(), flush=True)
    print(f"endgame: {time.time() - start:.0f}s wall", flush=True)


def main():
    what = sys.argv[1]
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    {"p4": p4, "split": split, "stalled": stalled, "glp": glp, "dial": dial, "endgame": endgame}[what](jobs)


if __name__ == "__main__":
    lower_priority()
    main()
