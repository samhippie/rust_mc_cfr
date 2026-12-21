"""Topic 07 follow-up 2: a lift at 2098 instead of shrinking its followers (leduc:ranks=9+mistake:10:0.5)

    python experiments/f07_lift.py cluster    UNDO's cycle windows at 1,000 and 4,000 (50 passes, as E19's
                                              r9m-1000 and r9m-4000) with the fixed binary, on the game and
                                              two scaled copies; topic 07's partner attribution on each, and
                                              the first window against E19's record pass for pass
    python experiments/f07_lift.py floor      topic 10's floor at infoset 2098: its reading g = k/S against
                                              what the fit reads on motion the infoset does not cause
    python experiments/f07_lift.py scores [JOBS]   UCF, UC (UCF without FREE) and both with MASS
                                              (/gainp:10:0.6:mass), 50,000 iterations, five rounding copies
                                              each (examples/audit_shift.rs: payoffs shifted by 0, 1e-13,
                                              0.0371, -0.2917, 0.618 x range; plain scoring, as audit_shift
                                              records it)
    python experiments/f07_lift.py mech       cycle windows (50 passes) of the four rules at 0, 1,000, 2,000,
                                              4,000 and 7,000 on the unscaled game: 2098's reading and lifts,
                                              and the crawl infosets' g

Prediction (topic 07 follow-up 2): with MASS, the run without FREE comes within 3x of UCF, and the
crawl infosets' g rises above 1e-3 within 5,000 iterations of 2098's first lift. Against: without
FREE it stays 10x or more behind, or the crawl persists.

Crawl infosets: topic 07's definition (t07's `crawl`): median g below 1e-3 over the window and a mean
movement above 0.01 a pass, in UNDO's windows at 1,000 and 4,000.

Writes results/f07-cluster.csv, f07-floor.csv, f07-lift.csv, f07-lift-cycle.csv; windows go to
F:/claude-hdd-scratch/rust_mc_cfr-lab/f07/r9m*/.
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
SHIFT = str(ROOT / "target-alt2" / "release" / "examples" / "audit_shift")
RESULTS = ROOT / "results"
SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f07")
BELOW_NORMAL = 0x00004000
GAME = "leduc:ranks=9+mistake:10:0.5"
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
RULES = {"ucf": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001" + T,
         "uc": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100" + T,
         "ucf+mass": "pdcfr+/gainp:10:0.6:mass/pace:0.1:undo/pacecap:100:0.001" + T,
         "uc+mass": "pdcfr+/gainp:10:0.6:mass/pace:0.1:undo/pacecap:100" + T}
UNDO = t07.UNDO_LABEL
COPIES = {"": "", "-s": "+scale:1.0000000001", "-t": "+scale:0.9999999999"}


def lab(*args, capture=False):
    r = subprocess.run([LAB, *map(str, args)], check=True, cwd=ROOT, creationflags=BELOW_NORMAL,
                       stdout=subprocess.PIPE if capture else subprocess.DEVNULL, text=True)
    return r.stdout if capture else None


def push_reading(c1, c2, theta):
    """topic 10's formula (experiments/t10_models.py push_reading): what the per-pass projected
    fit reads, over S, on an infoset moved only by an outside push with lag-1 and lag-2
    autocorrelations c1, c2"""
    return ((1 + theta) - (1 + 2 * theta) * c1 + theta * c2) / ((1 + theta) ** 2 + theta ** 2 - 2 * theta * (1 + theta) * c1)


def window(copy, T, rule=UNDO, passes=50, sub="r9m"):
    d = SCRATCH / f"{sub}{copy}"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"cycle-r9m-{T}.csv"
    if not path.exists():
        text = lab("cycle", "--games", GAME + COPIES[copy], "--algos", rule, "--steps", T, "--window", passes, "--jobs", 1,
                   "--out", path, capture=True)
        (d / f"cycle-r9m-{T}-log.txt").write_text(text, encoding="utf-8")
    return path


def cluster():
    rows = []
    for copy in COPIES:
        for T in (1000, 4000):
            t0 = time.time()
            path = window(copy, T)
            t07.E19 = path.parent  # t07.read_record reads E19/cycle-NAME.csv
            d = t07.record_analysis(f"r9m-{T}")
            d["record"] = f"r9m{copy}-{T}"
            d["copy"] = copy or "unscaled"
            rows.append(d)
            print(f"  r9m{copy}-{T}: {len(d)} moving infosets, {time.time() - t0:.0f} s", flush=True)
    out = pd.concat(rows)
    out.to_csv(RESULTS / "f07-cluster.csv", index=False)
    # the unscaled 1,000 window against E19's record, pass for pass
    e19 = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/e19/cycle-r9m-1000.csv")
    a = pd.read_csv(e19, usecols=["rule", "step", "infoset", "action", "sigma", "instant", "regret"])
    b = pd.read_csv(SCRATCH / "r9m" / "cycle-r9m-1000.csv", usecols=["rule", "step", "infoset", "action", "sigma", "instant", "regret"])
    a = a[a.rule == UNDO].set_index(["step", "infoset", "action"]).sort_index()
    b = b[b.rule == UNDO].set_index(["step", "infoset", "action"]).sort_index()
    common = a.index.intersection(b.index)
    diff = (a.loc[common, ["sigma", "instant", "regret"]] - b.loc[common, ["sigma", "instant", "regret"]]).abs().max()
    print(f"r9m-1000 against E19's record: {len(set(common.get_level_values(0)))} passes in common, max |diff| "
          f"{diff.to_dict()}", flush=True)
    (RESULTS / "f07-cluster-e19.txt").write_text(f"passes {len(set(common.get_level_values(0)))}\n{diff.to_string()}\n", encoding="utf-8")


def load(path, rule):
    a = pd.read_csv(path, usecols=["rule", "step", "infoset", "action", "sigma", "instant", "regret"])
    a = a[a.rule == rule].drop(columns="rule")
    i = pd.read_csv(Path(str(path).replace(".csv", ".infosets.csv")), usecols=["rule", "step", "infoset", "k", "scale", "pace", "cf_reach", "own_reach"])
    i = i[i.rule == rule].drop(columns="rule")
    return a, i


def reading(frames, infoset):
    """per pass at the infoset: g = k/S (S its positive regret sum), the scale, its played share
    of the action that varies most, its movement, and the push's lag autocorrelations (the
    push: the instant regret centred over actions, which the infoset's own strategy does not
    enter, along its main direction)"""
    a, i = frames
    a = a[a.infoset == infoset]
    i = i[i.infoset == infoset].set_index("step")
    sig = a.pivot(index="step", columns="action", values="sigma")
    inst = a.pivot(index="step", columns="action", values="instant")
    reg = a.pivot(index="step", columns="action", values="regret")
    S = reg.clip(lower=0).sum(axis=1)
    g = i.k / S.where(S > 0)
    rare = sig.var().idxmax()
    X = inst.sub(inst.mean(axis=1), axis=0).values
    X = X - X.mean(axis=0)
    c1 = c2 = np.nan
    if np.abs(X).max() > 0:
        u, sv, vt = np.linalg.svd(X, full_matrices=False)
        x = X @ vt[0]
        x = x - x.mean()
        if x.std() > 0:
            c1 = float(np.corrcoef(x[1:], x[:-1])[0, 1])
            c2 = float(np.corrcoef(x[2:], x[:-2])[0, 1])
    move = sig.diff().abs().sum(axis=1)
    return {"g_median": float(g.median()), "g_min": float(g.min()), "g_max": float(g.max()), "scale_median": float(i.scale.median()),
            "share_low": float(sig[rare].min()), "share_high": float(sig[rare].max()), "move": float(move.mean()),
            "c1": c1, "c2": c2, "S_first": float(S.iloc[0]), "S_last": float(S.iloc[-1]), "cf_reach": float(i.cf_reach.median())}


def jumps(frames):
    """per infoset, the passes where its positive regret sum grew by more than the pass's
    positive instant regrets could add (a MASS lift multiplies the regrets; so do a pace
    undo and a restart, which the rules without MASS show)"""
    a, _ = frames
    a = a.assign(pos=a.regret.clip(lower=0), ipos=a.instant.clip(lower=0))
    t = a.groupby(["infoset", "step"])[["pos", "ipos"]].sum().reset_index().sort_values(["infoset", "step"])
    prev = t.groupby("infoset").pos.shift()
    t["jump"] = (t.pos > prev * (1 + 1e-9) + t.ipos + 1e-300) & prev.notna()
    return t[t.jump]


def floor():
    rows = []
    for copy in COPIES:
        for T in (1000, 4000):
            path = SCRATCH / f"r9m{copy}" / f"cycle-r9m-{T}.csv"
            r = reading(load(path, UNDO), 2098)
            th = r["scale_median"]
            r.update({"record": f"r9m{copy}-{T}", "floor_formula": push_reading(r["c1"], r["c2"], th),
                      "floor_period2": 2 / (1 + 2 * th)})
            rows.append(r)
            print(r, flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "f07-floor.csv", index=False)


def scores(jobs):
    out = RESULTS / "f07-lift.csv"
    t0 = time.time()
    r = subprocess.run([SHIFT, "chaos", "50000", str(jobs), ";".join(RULES.values()), GAME], check=True, cwd=ROOT,
                       creationflags=BELOW_NORMAL, stdout=subprocess.PIPE, text=True)
    out.write_text(r.stdout, encoding="utf-8")
    print(f"scores: {time.time() - t0:.0f} s wall on {jobs} threads", flush=True)


def mech():
    crawl = pd.read_csv(RESULTS / "f07-cluster.csv")
    crawl = crawl[(crawl.g_median < 1e-3) & (crawl.move > 0.01) & (crawl["copy"] == "unscaled")]
    ids = sorted(set(crawl.infoset))
    print(f"crawl infosets (UNDO, unscaled, 1,000 and 4,000): {ids}", flush=True)
    rows = []
    for name, rule in RULES.items():
        for T in (0, 1000, 2000, 4000, 7000):
            t0 = time.time()
            path = window("", T, rule=rule, sub=f"r9m-{name.replace('+', '_')}")
            text = (path.parent / f"cycle-r9m-{T}-log.txt").read_text(encoding="utf-8")
            m = re.search(r"NashConv ([-0-9.e]+) at (\d+) and ([-0-9.e]+) at (\d+)", text)
            f = load(path, rule)
            j = jumps(f)
            r = reading(f, 2098)
            row = {"rule": name, "T": T, "nc_T": float(m.group(1)), "nc_TW": float(m.group(3)),
                   **{f"i2098_{k}": v for k, v in r.items()}, "i2098_jumps": int((j.infoset == 2098).sum()),
                   "jumps_all": len(j), "infosets_jumping": j.infoset.nunique()}
            gs, mv = [], []
            for I in ids:
                q = reading(f, I)
                gs.append(q["g_median"])
                mv.append(q["move"])
            gs, mv = np.array(gs), np.array(mv)
            row.update({"crawl_n": len(ids), "crawl_g_median": float(np.nanmedian(gs)), "crawl_g_min": float(np.nanmin(gs)),
                        "crawl_above_1e-3": int((gs >= 1e-3).sum()), "crawl_moving": int((mv > 0.01).sum()),
                        "crawl_crawling": int(((gs < 1e-3) & (mv > 0.01)).sum())})
            rows.append(row)
            print(f"  {name} {T}: {row} ({time.time() - t0:.0f} s)", flush=True)
            pd.DataFrame(rows).to_csv(RESULTS / "f07-lift-cycle.csv", index=False)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    t07.lower_priority()
    if part == "cluster":
        cluster()
    elif part == "floor":
        floor()
    elif part == "scores":
        scores(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    elif part == "mech":
        mech()
    else:
        sys.exit(__doc__)
    print("done", flush=True)
