"""Topic 20, first step: why the pace fails on duel:seed=24 (the undo at restarts).

    python experiments/t20_undo.py runs SET [ARM ...]   arms of ARMS on the copies of SET
    python experiments/t20_undo.py traces               every iteration of UCF and no pace, 82 copies
    python experiments/t20_undo.py windows              question 1's interventions (needs traces)
    python experiments/t20_undo.py takeback             what follows each lift of over 5 times, four arms
    python experiments/t20_undo.py kicks                question 3: the iterate after each restart, signal game
    python experiments/t20_undo.py account              leduc:bets=2-2: do shrinks compound over restarts
    python experiments/t20_undo.py merge                results/t20-*.csv and their .csv.gz

Every run is one process of one thread at below-normal priority, JOBS at a time, and a
finished part is never run again, so the script can be stopped and started at will.
"""
import gzip, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BULK = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t20")
LAB = BULK / "bin" / "lab-814bb49+t20.exe"
TRACE = BULK / "bin" / "t30_run-814bb49+t20.exe"
JOBS = int(os.environ.get("JOBS", "4"))
LOW = 0x4000  # below-normal priority

HEAD, TAIL = "pdcfr+/gainp:10:0.6", "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
CAP = "/pacecap:100:0.001"
ARMS = {
    "UCF": HEAD + "/pace:0.1:undo" + CAP + TAIL,
    "nopace": HEAD + TAIL,
    "noundo": HEAD + "/pace:0.1" + CAP + TAIL,
    "nolift": HEAD + "/pace:0.1:undo/undowin:0:0" + CAP + TAIL,
    "peak": HEAD + "/pace:0.1:undo/undopeak" + CAP + TAIL,
    "add": HEAD + "/pace:0.1:undo/undoadd" + CAP + TAIL,
    "fit": HEAD + "/fitmin:1e-13/fitskip/pace:0.1:undo" + CAP + TAIL,
    "fitmin": HEAD + "/fitmin:1e-13/pace:0.1:undo" + CAP + TAIL,
    "fitskip": HEAD + "/fitskip/pace:0.1:undo" + CAP + TAIL,
    # the pilot's other variants
    "noundo-nocap": HEAD + "/pace:0.1" + TAIL,
    "undo-nocap": HEAD + "/pace:0.1:undo" + TAIL,
    "undo-cap100": HEAD + "/pace:0.1:undo/pacecap:100" + TAIL,
    "undo-cap10": HEAD + "/pace:0.1:undo/pacecap:10" + TAIL,
}
DUEL = "duel:seed=24"
FIVE = [0, 1, -1, 2, -2]
# set: (game, copies, steps, copies per process)
SETS = {
    "old": (DUEL, list(range(-20, 21)), 50_000, 41),
    "new": (DUEL, list(range(101, 142)), 50_000, 41),
    "bets": ("leduc:bets=2-2", FIVE, 50_000, 1),
    "signal": ("signal:seed=554+mistake:30:1:257", FIVE, 50_000, 1),
    "suits": ("leduc:ranks=6:suits=4", [0, 1, -1], 12_000, 1),
}


def copy(game, k):
    return game if k == 0 else f"{game}+scale:{1 + k * 1e-10:.10f}"


def grid(steps):
    return np.unique(np.round(np.geomspace(100, steps, 315)).astype(int))


def lab(games, rule, steps, out, points=None):
    if out.exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_suffix(".part")
    at = ",".join(map(str, grid(steps) if points is None else points))
    r = subprocess.run([str(LAB), "run", "--games", ",".join(games), "--algos", rule, "--est", "full", "--steps", str(steps), "--at", at,
                        "--jobs", "1", "--out", str(part)], capture_output=True, text=True, creationflags=LOW)
    if r.returncode:
        raise SystemExit(f"{out.name}: {r.stderr[-400:]}")
    os.replace(part, out)


def runs(name, arms):
    game, copies, steps, chunk = SETS[name]
    jobs = [(copies[i:i + chunk], a) for i in range(0, len(copies), chunk) for a in arms]
    points = grid(steps)[::15] if name == "suits" else None  # scoring this game costs as much as an iteration

    def one(job):
        ks, a = job
        lab([copy(game, k) for k in ks], ARMS[a], steps, BULK / "runs" / f"{name}_{a}_{ks[0]}.csv", points)
        print(name, a, ks[0], "done", flush=True)

    with ThreadPoolExecutor(JOBS) as ex:
        list(ex.map(one, jobs))


def trace(k, arm, to=50_000):
    """States of every iteration of one duel copy (examples/t30_run.rs), as arrays"""
    out = BULK / "trace" / f"{arm}_{k}"
    out.parent.mkdir(parents=True, exist_ok=True)
    if not Path(f"{out}.info").exists():
        subprocess.run([str(TRACE), copy(DUEL, k), ARMS[arm], "100", str(to), "5e-13", "1", str(to), str(out)], check=True, capture_output=True,
                       creationflags=LOW)
    n, m = [int(v) for v in open(f"{out}.info").read().split()[:2]]
    states = pd.read_csv(f"{out}.states")
    width = 3 * n + 2 * m
    b = np.fromfile(f"{out}.bin")[:len(states) * width].reshape(len(states), width)
    keep = ~states.duplicated("iteration").to_numpy()
    states, b = states[keep], b[keep]
    ai = np.repeat(np.arange(n), m // n)
    instant, regret = b[:, 3 * n:3 * n + m], b[:, 3 * n + m:]
    sums = np.stack([np.maximum(regret[:, ai == i], 0).sum(1) for i in range(n)], 1)
    curve = pd.read_csv(f"{out}.csv")
    return dict(it=states.iteration.to_numpy(), restarts=states.restarts.to_numpy(), theta=b[:, :n], pace=b[:, n:2 * n], k=b[:, 2 * n:3 * n],
                sums=sums, instant=instant, regret=regret, ai=ai, curve=curve)


def undone(d):
    """The states just after a restart that took back a shrink. (The restart counter also counts
    reanchors, which leave the sums and the pace's products alone.) Their iteration is the `step`
    of `lab run --events`, and the t of /undowin."""
    r = np.flatnonzero(np.diff(d["restarts"]) > 0) + 1
    return r[(d["pace"][r] == 1).all(1) & (d["pace"][r - 1] < 1).any(1)]


def solved_at(d):
    c = d["curve"]
    ok = np.flatnonzero(c[["nash_conv", "nash_conv_last"]].min(axis=1).to_numpy() <= 1e-12)
    return int(c.iteration.iloc[ok[0]]) if len(ok) else 0


def moves(d):
    """|dx|^2 of every pass per infoset, from the strategies the stored regrets and guesses give"""
    ai = d["ai"]
    q = np.maximum(np.maximum(d["regret"], 0) + d["theta"][:, ai] * d["instant"], 0)
    tot = np.stack([q[:, ai == i].sum(1) for i in range(ai.max() + 1)], 1)
    x = q / np.maximum(tot[:, ai], 1e-300)
    return np.stack([((x[1:] - x[:-1])[:, ai == i] ** 2).sum(1) for i in range(ai.max() + 1)], 1)


def traces():
    jobs = [(k, a) for s in ("old", "new") for k in SETS[s][1] for a in ("UCF", "nopace")]
    with ThreadPoolExecutor(JOBS) as ex:
        list(ex.map(lambda j: trace(*j, to=50_000 if j[1] == "UCF" else 4_000) and None, jobs))
    lifts, ends = [], []
    for s in ("old", "new"):
        for k in SETS[s][1]:
            d, off = trace(k, "UCF"), trace(k, "nopace", 4_000)
            w = (off["it"] >= 1_000) & (off["it"] <= 3_000)
            ref, kref = np.median(off["sums"][w], axis=0), np.median(off["k"][(off["it"] > 300) & (off["it"] < 2_000)], axis=0)
            at = solved_at(d)
            r = undone(d)
            for i in r:
                for j in range(4):
                    lifts.append((s, k, at, int(d["it"][i]), j, d["sums"][i - 1, j], d["sums"][i, j], d["pace"][i - 1, j], ref[j]))
            dx, changed = moves(d), np.diff(d["k"], axis=0) != 0
            for j in range(4):
                u = np.flatnonzero(changed[:, j])
                ends.append((s, k, at, int(d["it"][-1]), int(d["it"][r[-1]]), j, d["sums"][-1, j], d["k"][-1, j], kref[j], ref[j],
                             int(d["it"][u[-1] + 1]) if len(u) else 0, float(np.sqrt(np.median(dx[-2_000:, j])))))
    pd.DataFrame(lifts, columns="set copy solved_at iteration infoset before after product nopace_sum".split()).to_csv(ROOT / "results/t20-lifts.csv", index=False)
    pd.DataFrame(ends, columns="set copy solved_at end last_restart infoset sum k nopace_k nopace_sum k_last_changed move".split()).to_csv(
        ROOT / "results/t20-ends.csv", index=False)


def windows():
    """Question 1. cancel: UCF, but no lift from its largest one before 15,000 on (copies that stay
    unsolved). impose: no lifts, but the full one at the restart where it would be largest."""
    lifts = pd.read_csv(ROOT / "results/t20-lifts.csv")
    jobs = []
    for (s, k), d in lifts[lifts.set == "new"].groupby(["set", "copy"]):
        if d.solved_at.iloc[0] == 0:
            e = d[d.iteration < 15_000]
            n = int(e.iteration[(e.after / e.nopace_sum).idxmax()])
            jobs.append(("cancel", k, n, ARMS["UCF"].replace(":undo", f":undo/undowin:0:{n}")))
        d = trace(k, "nolift")
        at = solved_at(d) or 50_000
        r = undone(d)
        r = r[(d["it"][r] >= 1_000) & (d["it"][r] < at)]
        if len(r):
            i = r[np.argmin(d["pace"][r - 1].min(1))]
            n = int(d["it"][i])
            jobs.append(("impose", k, n, ARMS["UCF"].replace(":undo", f":undo/undowin:{n}:{n + 1}")))

    def one(job):
        what, k, n, rule = job
        lab([copy(DUEL, k)], rule, 50_000, BULK / "runs" / f"win_{what}_{k}.csv")
        return what, k, n

    with ThreadPoolExecutor(JOBS) as ex:
        pd.DataFrame(list(ex.map(one, jobs)), columns=["what", "copy", "from"]).to_csv(ROOT / "results/t20-windows.csv", index=False)


def takeback():
    """Every lift of a sum by over 5 times at a restart: the gain read then and a pass later, and
    after how many passes the sum is within twice what it was (-1: not before the next restart).
    And per copy how far the sums stand above the no-pace run's, from iteration 1,000 on."""
    lifts = pd.read_csv(ROOT / "results/t20-lifts.csv")
    ref = lifts[lifts.set == "new"].groupby(["copy", "infoset"]).nopace_sum.first()
    jobs = [(a, k) for a in ("UCF", "fitskip", "peak", "nolift") for k in SETS["new"][1]]
    with ThreadPoolExecutor(JOBS) as ex:
        list(ex.map(lambda j: trace(j[1], j[0]) and None, jobs))
    rows, levels = [], []
    for a, k in jobs:
        d = trace(k, a)
        s, r = d["sums"], undone(d)
        for n, i in enumerate(r):
            end = r[n + 1] if n + 1 < len(r) else len(s)
            for j in np.flatnonzero(s[i] / s[i - 1] > 5):
                w = np.flatnonzero(s[i:end, j] < 2 * s[i - 1, j])
                i1 = min(i + 1, len(s) - 1)
                rows.append((a, k, int(d["it"][i]), int(j), s[i - 1, j], s[i, j], d["k"][i, j] / s[i, j], d["k"][i1, j] / s[i1, j], int(w[0]) if len(w) else -1))
        late = d["it"] > 1_000
        levels.append((a, k, len(r), float(np.median((s[late] / ref.loc[k].to_numpy()).max(1)))))
    pd.DataFrame(rows, columns="arm copy iteration infoset before after g_at g_next taken_back".split()).to_csv(ROOT / "results/t20-takeback.csv", index=False)
    pd.DataFrame(levels, columns="arm copy restarts largest_over_nopace".split()).to_csv(ROOT / "results/t20-levels.csv", index=False)


def kicks():
    """Question 3: per restart on the signal game, the candidate's NashConv, the iterate's at the
    next check, and its worst before the next restart"""
    game = SETS["signal"][0]
    jobs = [(a, k) for a in ("UCF", "nopace", "noundo", "peak", "fitskip") for k in (0, 1)]

    def one(job):
        a, k = job
        out = BULK / "kicks" / f"{a}_{k}"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not Path(f"{out}.csv").exists():
            subprocess.run([str(LAB), "run", "--games", copy(game, k), "--algos", ARMS[a], "--est", "full", "--steps", "50000", "--jobs", "1", "--events",
                            f"{out}_events.csv", "--out", f"{out}.part"], check=True, capture_output=True, creationflags=LOW)
            os.replace(f"{out}.part", f"{out}.csv")
        e = pd.read_csv(f"{out}_events.csv")
        r = list(e.index[e.kind.isin(["average", "extrapolated", "trend"])]) + [len(e)]
        rows = []
        for i, j in zip(r, r[1:]):
            w = e.iterate[i + 1:j]
            start = np.nanmin([e.average[i], e.extrapolated[i]])
            rows.append((a, k, int(e.step[i]), start, w.iloc[0] if len(w) else np.nan, w.max() if len(w) else np.nan))
        return rows

    with ThreadPoolExecutor(JOBS) as ex:
        rows = sum(ex.map(one, jobs), [])
    pd.DataFrame(rows, columns="arm copy iteration start next worst".split()).to_csv(ROOT / "results/t20-kicks.csv", index=False)


def account(to=6_000):
    """leduc:bets=2-2, five copies, every iteration to 6,000: per infoset the net shrink at the
    end, the product of the pace's factors since the start times what restarts gave back, and the
    sum over the no-pace run's (its median over the last 2,000 states)"""
    sys.path.insert(0, str(ROOT / "experiments"))
    import t18_map as M
    import t19_ladder as L19

    game = SETS["bets"][0]
    off = L19.Coordinates(M.engine(game, "1")).off.astype(int)

    def states(arm, k):
        out = BULK / "bets" / f"{arm}_{k}"
        out.parent.mkdir(parents=True, exist_ok=True)
        if not Path(f"{out}.info").exists():
            subprocess.run([str(TRACE), copy(game, k), ARMS[arm], "100", str(to), "1e-15", "1", str(to), str(out)], check=True, capture_output=True,
                           creationflags=LOW)
        n, m = [int(v) for v in open(f"{out}.info").read().split()[:2]]
        assert n == len(off) - 1 and m == off[-1]
        st = pd.read_csv(f"{out}.states")
        width = 3 * n + 2 * m
        b = np.fromfile(f"{out}.bin")[:len(st) * width].reshape(len(st), width)
        keep = ~st.duplicated("iteration").to_numpy()
        st, b = st[keep], b[keep]
        return dict(it=st.iteration.to_numpy(), restarts=st.restarts.to_numpy(), pace=b[:, n:2 * n].copy(),
                    sums=np.add.reduceat(np.maximum(b[:, 3 * n + m:], 0), off[:-1], axis=1), curve=pd.read_csv(f"{out}.csv"))

    rows = []
    for k in FIVE:
        ref = np.median(states("nopace", k)["sums"][-2_000:], axis=0)
        for arm in ("UCF", "noundo", "nolift", "peak", "add"):
            d = states(arm, k)
            s, p, r = d["sums"], d["pace"], undone(d)
            net = np.ones(p.shape[1])
            for i in r:
                # a restart gives back 1/product (UCF), nothing, or what the sums show
                back = 1 / p[i - 1] if arm == "UCF" else 1.0 if arm in ("nolift", "noundo") else np.clip(s[i] / np.maximum(s[i - 1], 1e-300), 1, 1 / p[i - 1])
                net = net * p[i - 1] * back
            net = net * p[-1]
            for i in np.flatnonzero(ref > 0):
                rows.append((arm, k, int(d["it"][-1]), len(r), int(i), net[i], s[-1, i] / ref[i]))
    pd.DataFrame(rows, columns="arm copy end restarts infoset net over_nopace".split()).to_csv(ROOT / "results/t20-account.csv", index=False)


def merge():
    rows = []
    for f in sorted((BULK / "runs").glob("*.csv")):
        s, a = f.stem.split("_")[:2]
        d = pd.read_csv(f)
        d.insert(0, "set", s)
        d.insert(1, "arm", a)
        d["seconds"] = d.seconds.round(0).astype(int)
        for c in ("nash_conv", "nash_conv_last"):
            d[c] = d[c].map("{:.5g}".format)
        rows.append(d[["set", "arm", "game", "steps", "seconds", "nash_conv", "nash_conv_last"]])
    pd.concat(rows).to_csv(ROOT / "results/t20-runs.csv", index=False)
    for f in (ROOT / "results").glob("t20-*.csv"):
        with open(f, "rb") as a, gzip.GzipFile(f"{f}.gz", "wb", mtime=0) as b:
            shutil.copyfileobj(a, b)


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "runs":
        runs(sys.argv[2], sys.argv[3:] or list(ARMS))
    else:
        {"traces": traces, "windows": windows, "takeback": takeback, "kicks": kicks, "account": account, "merge": merge}[what]()
