"""Topic 07 follow-up 5: P8 on ten 400-pass UNDO windows per game, with the fixed `lab cycle`

    python experiments/f07_windows.py events     UNDO at 100,000 iterations with --events (where its
                                                 restarts fall), on both games and a scaled copy of each
    python experiments/f07_windows.py windows    the 400-pass `lab cycle` windows (F:, see SCRATCH; POSITIONS, plus EARLY on duel)
    python experiments/f07_windows.py match      each window against `lab run`: the last iterate's
                                                 NashConv at the window's first and last pass
    python experiments/f07_windows.py old        the old records against each other and the new windows,
                                                 pass for pass (E19's 100-pass windows, topic 07's 400)
    python experiments/f07_windows.py p8         topic 07's P8 measure on every new window

UNDO is E19's `pdcfr+/gainp:10:0.6/pace:0.1:undo/restart-avg:0.5:1.5/extrapolate:10:10/sparse`.
Windows sit inside the stretches without a restart (checked against the events of the same run):
on `leduc:bets=2-2` UNDO's last restart is at 886, on `duel:seed=24` the stretches run 9,665 to
27,914 and 27,914 to 47,720 (the same restarts as E18's record). The main set is the unscaled game;
the same positions on the copy scaled by 1.0000000001 are an extra set, used where they also fall
inside a stretch.

Matching (`match`): `lab cycle --steps T` stops after T iterations, while `lab run` counts each
restart check as an iteration of its budget. So the run's state after T iterations is its checkpoint
at T + c(T), c(T) the checks made by then, read from the events (`work` - `step` of the first event
after T; the run's total if none). A window matches its run when the last iterate's NashConv the
cycle prints at T and at T + 400 (over the payoff range, to 4 significant digits) equals the run's
nash_conv_last at those checkpoints over the range, rounded the same way (both precise); the
checkpoints one budget unit before and after are compared too, to show the test tells iterations
apart.

P8 (`p8`): topic 07's measure, unchanged (t07's `p8`): per pass of an infoset that shrinks in the
window, with 20 passes before and after inside it, the sum of |dr|^2 over the 20 after over the 20
before, at the infoset (own) and summed over the other player's infosets below it (opponent).

Writes results/f07-undo-events.csv, f07-undo-runs.csv, f07-windows.csv, f07-match.csv,
f07-oldmatch.csv and f07-p8.csv.
"""

import importlib.util
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("t07_driver", ROOT / "experiments" / "t07_coupling.py")
t07 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t07)

LAB = t07.LAB
RESULTS = ROOT / "results"
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f07")
BELOW_NORMAL = 0x00004000
UNDO = t07.UNDO_LABEL
WINDOW = 400
GAMES = {"bets": "leduc:bets=2-2", "d24": "duel:seed=24"}
COPIES = {"": "", "-s": "+scale:1.0000000001"}
POSITIONS = {"bets": [1500, 3000, 5000, 7500, 10000, 15000, 20000, 25000, 30000, 40000],
             "d24": [10500, 13000, 16000, 20000, 24000, 30000, 34000, 38000, 42000, 46000]}
# duel:seed=24's long stretches hold no shrinks at all (the pace's count does not move), so an
# extra set of windows sits in its shorter stretches before them, where the pace still shrinks
# (chosen from each copy's own restarts; added after the first windows were read)
EARLY = {("d24", ""): [2000, 2500, 3000, 3600, 4100, 4650, 5400, 6100, 7500, 9000],
         ("d24", "-s"): [500, 1000, 1500, 2000, 2500, 3000, 4000, 4900, 5600, 7300]}
RANGES = {"leduc:bets=2-2": None, "duel:seed=24": None}  # filled from results/features.csv
BUDGET = 100000  # past every window, so each has a check after it (the restarts up to 50,000 are the same)


def lab(*args, capture=False):
    r = subprocess.run([LAB, *map(str, args)], check=True, cwd=ROOT, creationflags=BELOW_NORMAL,
                       stdout=subprocess.PIPE if capture else subprocess.DEVNULL, text=True)
    return r.stdout if capture else None


def game_name(tag, copy):
    return GAMES[tag] + COPIES[copy]


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def events():
    ev = RESULTS / "f07-undo-events.csv"
    out = RESULTS / "f07-undo-runs.csv"
    for p in (ev, out):
        if p.exists():
            p.unlink()
    names = [game_name(t, c) for t in GAMES for c in COPIES]
    lab("run", "--games", ",".join(names), "--algos", UNDO, "--est", "full", "--steps", BUDGET, "--points", 4,
        "--jobs", 4, "--events", ev, "--out", out)


def restarts():
    e = pd.read_csv(RESULTS / "f07-undo-events.csv")
    return {g: sorted(x[x.kind.isin(["average", "extrapolated", "trend"])].step) for g, x in e.groupby("game")}


def windows():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    rs = restarts()
    rows = []
    for tag in GAMES:
        for copy in COPIES:
            name = game_name(tag, copy)
            for T, wset in [(T, "long stretches") for T in POSITIONS[tag]] + [(T, "early stretches") for T in EARLY.get((tag, copy), [])]:
                inside = not any(T < s <= T + WINDOW + 20 for s in rs[name])
                path = SCRATCH / f"cycle-{tag}{copy}-{T}-w{WINDOW}.csv"
                t0 = time.time()
                if not path.exists():
                    text = lab("cycle", "--games", name, "--algos", UNDO, "--steps", T, "--window", WINDOW, "--jobs", 1,
                               "--out", path, capture=True)
                    (SCRATCH / f"cycle-{tag}{copy}-{T}-w{WINDOW}-log.txt").write_text(text, encoding="utf-8")
                text = (SCRATCH / f"cycle-{tag}{copy}-{T}-w{WINDOW}-log.txt").read_text(encoding="utf-8")
                m = re.search(r"NashConv ([-0-9.e]+) at (\d+) and ([-0-9.e]+) at (\d+)(?:; pace: (\d+) shrinks)?", text)
                last_restart = max([s for s in rs[name] if s <= T], default=0)
                rows.append({"tag": tag, "copy": copy or "unscaled", "game": name, "set": wset, "T": T, "inside_stretch": inside,
                             "last_restart_before": last_restart, "nc_T": float(m.group(1)), "nc_TW": float(m.group(3)),
                             "pace_shrinks_run": int(m.group(5)) if m.group(5) else np.nan, "seconds": time.time() - t0})
                print(f"  {name} {T}: {text.strip()} ({time.time() - t0:.0f} s)", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "f07-windows.csv", index=False)


def checks_by(ev, T):
    """checks the run has made after T iterations"""
    later = ev[ev.step > T]
    if len(later):
        r = later.iloc[0]
        return int(r.work - r.step)
    return None


def match():
    f = pd.read_csv(RESULTS / "features.csv").set_index("game")["range"]
    for g in RANGES:
        RANGES[g] = float(f[g])
    w = pd.read_csv(RESULTS / "f07-windows.csv")
    e = pd.read_csv(RESULTS / "f07-undo-events.csv")
    out = RESULTS / "f07-match-runs.csv"
    if out.exists():
        out.unlink()
    rows = []
    for name, ws in w.groupby("game"):
        ev = e[e.game == name].sort_values("step")
        targets = {}
        for T in ws["T"]:
            for t in (T, T + WINDOW):
                c = checks_by(ev, t)
                if c is None:
                    raise RuntimeError(f"{name}: no event after {t}; extend the budget")
                targets[t] = t + c
        # the checkpoints themselves, and one budget unit either side (a different iteration, or
        # the same one before a check), to show the comparison can tell them apart
        at = sorted({b + k for b in targets.values() for k in (-1, 0, 1)})
        lab("run", "--games", name, "--algos", UNDO, "--est", "full", "--steps", max(at) + 1, "--points", 1,
            "--at", ",".join(map(str, at)), "--jobs", 1, "--out", out)
        r = pd.read_csv(out)
        r = r[r.game == name].set_index("steps")
        # a check moves the budget by two or more, so neighbouring targets can stop at one state
        r = r[~r.index.duplicated()]
        rng = RANGES[name.split("+scale")[0]] * (1.0000000001 if "+scale:1.0000000001" in name else 1.0)

        def sig4(v):
            return float(f"{v:.3e}")
        for _, x in ws.iterrows():
            for t, col in ((x["T"], "nc_T"), (x["T"] + WINDOW, "nc_TW")):
                b = targets[t]
                cyc = float(x[col])
                row = {"game": name, "T": int(x["T"]), "at": int(t), "budget": b, "cycle_nc_last": cyc}
                for k, lab_k in ((-1, "before"), (0, "run"), (1, "after")):
                    v = float(r.at[b + k, "nash_conv_last"]) / rng if b + k in r.index else np.nan
                    row[f"{lab_k}_nc_last"] = v
                    row[f"{lab_k}_match"] = bool(sig4(v) == cyc)
                rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f07-match.csv", index=False)
    print(d.to_string())


def read_actions(path, rule=UNDO, steps=None):
    a = pd.read_csv(path, usecols=["rule", "step", "infoset", "action", "sigma", "instant", "regret"])
    a = a[a.rule == rule].drop(columns="rule")
    if steps is not None:
        a = a[a.step.isin(steps)]
    return a.set_index(["step", "infoset", "action"]).sort_index()


def compare(a, b):
    """pass-for-pass comparison over the steps both hold: the largest |difference| of sigma and of
    the regret sum, and the first step where any value differs"""
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return {"common_passes": 0}
    x, y = a.loc[common], b.loc[common]
    ds = (x.sigma - y.sigma).abs()
    dr = (x.regret - y.regret).abs()
    diff = (ds > 0) | (dr > 0) | ((x.instant - y.instant).abs() > 0)
    steps = common.get_level_values(0)
    first = int(steps[diff.values].min()) if diff.any() else None
    return {"common_passes": int(len(set(steps))), "max_dsigma": float(ds.max()), "max_dregret": float(dr.max()),
            "identical": bool(not diff.any()), "first_differing_step": first}


def old():
    E19 = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/e19")
    T07 = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t07")
    rows = []
    pairs = [("bets", 1500), ("bets", 3000), ("bets", 10000)]
    for tag, T in pairs:
        steps = list(range(T + 1, T + 101))
        e19 = read_actions(E19 / f"cycle-{tag}-{T}.csv", steps=steps)
        t07w = T07 / f"cycle-{tag}-{T}-w400.csv"
        new = SCRATCH / f"cycle-{tag}-{T}-w{WINDOW}.csv"
        a07 = read_actions(t07w, steps=steps) if t07w.exists() else None
        anew = read_actions(new, steps=steps) if new.exists() else None
        if a07 is not None:
            rows.append({"window": f"{tag}-{T}", "first": "E19 100-pass record", "second": "topic 07 400-pass (old lab cycle)", **compare(e19, a07)})
        if anew is not None:
            rows.append({"window": f"{tag}-{T}", "first": "E19 100-pass record", "second": "fixed lab cycle", **compare(e19, anew)})
        if a07 is not None and anew is not None:
            rows.append({"window": f"{tag}-{T}", "first": "topic 07 400-pass (old lab cycle)", "second": "fixed lab cycle", **compare(a07, anew)})
    for tag, T in [("d24", 3000), ("d24", 12000), ("d24", 20000)]:
        # the fixed binary's own window at E19's positions (made here, 100 passes)
        path = SCRATCH / f"cycle-{tag}-{T}-w100.csv"
        if not path.exists():
            lab("cycle", "--games", GAMES[tag], "--algos", UNDO, "--steps", T, "--window", 100, "--jobs", 1, "--out", path)
        steps = list(range(T + 1, T + 101))
        rows.append({"window": f"{tag}-{T}", "first": "E19 100-pass record", "second": "fixed lab cycle",
                     **compare(read_actions(E19 / f"cycle-{tag}-{T}.csv", steps=steps), read_actions(path, steps=steps))})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f07-oldmatch.csv", index=False)
    print(d.to_string())


def p8_window(path, game, below):
    """t07.p8 on a window file at `path` (the same computation, the file given directly)"""
    a = pd.read_csv(path, usecols=["rule", "step", "infoset", "action", "sigma", "instant", "regret"])
    a = a[a.rule == UNDO].drop(columns="rule")
    inf = pd.read_csv(Path(str(path).replace(".csv", ".infosets.csv")), usecols=["rule", "step", "infoset", "player", "pace"])
    inf = inf[inf.rule == UNDO].drop(columns="rule")
    before = after = 20
    a = a.sort_values(["infoset", "action", "step"])
    a["dr"] = a.groupby(["infoset", "action"]).instant.diff()
    dr2 = a.assign(d2=a.dr ** 2).groupby(["infoset", "step"]).d2.sum(min_count=1).unstack("infoset")
    inf = inf.sort_values(["infoset", "step"])
    inf["factor"] = inf.pace / inf.groupby("infoset").pace.shift()
    inf["shrink"] = inf.factor < 1 - 1e-12
    inf["first"] = inf.shrink & ~inf.groupby("infoset").shrink.shift(fill_value=False)
    steps = sorted(dr2.index)
    lo, hi = steps[0], steps[-1]
    rows = []
    inf = inf[inf.infoset.isin(set(inf[inf.shrink].infoset))]
    for _, ev in inf.iterrows():
        s, I = int(ev.step), int(ev.infoset)
        if s - before < lo + 1 or s + after > hi:
            continue
        Js = sorted(below.get(I, ()))
        pre = range(s - before, s)
        post = range(s + 1, s + after + 1)
        own_pre, own_post = dr2.loc[pre, I].sum(), dr2.loc[post, I].sum()
        opp_pre = dr2.loc[pre, Js].sum().sum() if Js else np.nan
        opp_post = dr2.loc[post, Js].sum().sum() if Js else np.nan
        rows.append({"infoset": I, "step": s, "event": "first shrink" if ev["first"] else ("shrink" if ev.shrink else "none"),
                     "factor": ev.factor, "below": len(Js), "own_rise": own_post / own_pre if own_pre > 0 else np.nan,
                     "opp_rise": opp_post / opp_pre if opp_pre > 0 else np.nan})
    return pd.DataFrame(rows)


def p8():
    w = pd.read_csv(RESULTS / "f07-windows.csv")
    below = {}
    for tag, game in GAMES.items():
        b = {}
        for I, J in t07.descendants(t07.t03.export(game)):
            b.setdefault(I, set()).add(J)
        below[tag] = b
    out = []
    for _, x in w.iterrows():
        copy = "" if x["copy"] == "unscaled" else x["copy"]
        path = SCRATCH / f"cycle-{x.tag}{copy}-{x['T']}-w{WINDOW}.csv"
        d = p8_window(path, x.game, below[x.tag])
        d.insert(0, "window", f"{x.tag}{copy}-{x['T']}")
        d.insert(1, "game", x.game)
        d.insert(2, "copy", x["copy"])
        d.insert(3, "set", x["set"])
        d.insert(4, "inside_stretch", x.inside_stretch)
        out.append(d)
        print(f"  {path.name}: {len(d)} rows, {int((d.event == 'first shrink').sum()) if len(d) else 0} first shrinks", flush=True)
    pd.concat(out).to_csv(RESULTS / "f07-p8.csv", index=False)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    t07.lower_priority()
    {"events": events, "windows": windows, "match": match, "old": old, "p8": p8}.get(part, lambda: sys.exit(__doc__))()
    print("done", flush=True)
