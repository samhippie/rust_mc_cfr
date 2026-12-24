"""Topic 41, first half: where UCF fails on topic 37's "neither" games, and what the two regret sums do after every late restart

    python experiments/t41_undo.py pilot      some numbers of the analysis session's pilot again (draws 1 to 10, copies 1 and 2), printed
    python experiments/t41_undo.py runs       draws 11 to 40, copies 1 to 5, the three RULES, 2 million passes                 -> results/t41-runs.csv
    python experiments/t41_undo.py restarts   every run again up to 400 passes past its last late restart, with every pass    -> results/t41-restarts.csv.gz
    python experiments/t41_undo.py gain       from the same recordings: passes 1 to 60 after every late restart of UCF         -> t41-gain.csv.gz in HOME (7 MB)
    python experiments/t41_undo.py beyond     the failing runs, every pass up to 30,000 after the last useful restart (added after seeing `tables`)  -> results/t41-beyond.csv
    python experiments/t41_undo.py tables     P1, P2 and the gain's medians                                                    -> results/t41-tables.md

Definitions: research_topics_3/41-when-the-undo-throws-a-run-out.md, "Amendments before the runs".

THE GAMES. t37_rare.tree(n, "undecided", "neither", 1e-3), copy k by t36_games.nudge. Each player has one decision with four actions (i, a): i counts in the usual
case, a in the event. `range` is the largest payoff of the tree minus the smallest; every error here is a NashConv over it. A run ends after 2 million passes, restart
checks counted in, as `lab run --steps` counts them. Every other pass number here is without the checks.

THE WORDS. Failed: the answer's error is 1e-11 or more at the end. Late restart: its error is under 1e-4 and at least 1e-11. Kinds: `average` and `extrapolated` set
the strategies and undo the pace, `reanchor` only starts the average again. Window: the 400 passes after a restart, cut before the next restart and at the run's end.
Product: of the two sums of positive regrets. Edge: the product below which the equilibrium repels without a prediction, a quarter of the largest eigenvalue of what one
pass of both players does to a small step (`edge`), at the restart's strategies, on the actions with a share above 1e-9 (edge) or 1e-4 (edge4); 0 if a player plays one
action. By the formula it is c^2 (p^2 + (1 - p)^2) (q^2 + (1 - q)^2) (formula).

t41-runs.csv, a row a run: draw, copy, rule, failed; answer, last: the error of the answer and of the last strategy at the end; solved: the first checkpoint (150 a
decade, checks counted in) with the answer under 1e-11, empty if none; restarts, late, below: all restarts, the late ones, those under 1e-11; last_late, last_error: the
last late restart's pass and error; end: the run's passes, give or take 5; range; cpu: processor seconds.

t41-restarts.csv.gz, a row a restart: draw, copy, rule, failed, pass, kind, error, late (0: under 1e-11, listed without a state); wait: passes to the next restart or the
end; useful: 1 for the last late restart of a failing run; before1, before2, before: the sums at player 1's and 2's decision and their product after the pass before the
restart; after1, after2, after: right after the restart; pace1, pace2: the products of the pace's factors since the last undo, after the pass before; window: its passes;
low, low_at: the lowest product in the window and how many passes after the restart; low1, low2: the sums then; edge, edge4, formula; under, under4: 1 if low is below edge,
edge4; played1, played2 and 4played1, 4played2: actions with a share above 1e-9 and 1e-4 in the restart's strategies; fewest1, fewest2: the fewest above 1e-9 in the window;
worst, worst_at: the largest error of the last strategy in the window, and when; stands: the error of the restart's strategies, worked out here from the recording.

t41-gain.csv.gz, a row a pass and decision, UCF only: draw, copy, failed, useful, pass (the restart's), kind, under, after (passes since the restart, 1 to 60, within the
window), player; sum; g: the gain's reading after that pass, k / sum; seen: the same before the pace changed the sum in that pass, what the pace went by; true: 4 edge /
product, the loop's gain; own: this pass's reading alone over the sum (from k's running
mean; empty if the strategy moved by 1e-9 or less, then the pass isn't read); move: the size (L2) of the strategy's last move, the one this pass's reading is about; usual,
event, rest: the squared parts of the move along i, along a, and what is left, as shares of its square; pace: the product of the pace's factors.

t41-beyond.csv, a row a failing run, added because half of them don't undershoot within the window: draw, copy, rule, pass, kind, error, wait; lift1, lift2: the sums right after
the restart over those a pass before; start: product over edge right after the restart; under: as above; crossed: the first of the FAR passes with the product under the edge;
low: the lowest product over the edge among them; out: the first pass with the last strategy's error above 1e-3; out_product, out_scale1, out_scale2: the product over the edge
and the guess's scales then; worst, worst_at; at400: the product over the edge 400 passes after; g1, g2, step: the gain's readings then and the size of the last move.

HOW THE STATE IS RECORDED. `lab run --diag-every 1`, condensed to the passes needed and deleted at once; if its file would pass BIG bytes, t21_run records only the windows.
Either way the repeated run is compared with the long one (`same`). Parts are in F:/claude-hdd-scratch/rust_mc_cfr-lab/t41, so a stopped stage goes on where it was. JOBS (6;
7 at most) runs at a time at idle priority; nothing new starts while the ML training is above t34_runs.LIMIT seconds an iteration, or after HOURS core-hours in all.
"""
import io
import itertools
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

JOBS = min(7, int(os.environ.setdefault("JOBS", "6")))                      # before the imports: n16_runs sets it

import numpy as np
import pandas as pd

import t36_games as G
import t37_rare as X
from t34_runs import LIMIT, RESULTS, room, training

HOME, HOURS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t41"), 0.7
TAIL = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
RULES = {"UCF": "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001" + TAIL, "UCF, no undo": "pdcfr+/gainp:10:0.6/pace:0.1/pacecap:100:0.001" + TAIL, "R/sparse": "pdcfr+" + TAIL}
EPS, STEPS, LATE, DONE, WINDOW, READ = 1e-3, 2_000_000, 1e-4, 1e-11, 400, 60
CUTS, MEMORY, BIG, FAR, OUT = (1e-9, 1e-4), 10, 2e8, 30_000, 1e-3
DRAWS, COPIES = range(11, 41), range(1, 6)
SETS = ["average", "extrapolated"]                                          # the restarts that set the strategies
PILOT = Path("C:/Users/Sam/repos/claude-scratch/research_topics_3/41-pilot/ablation.csv")
SEEN, LOCK = dict(at=0.0, now=0.0, spent=0.0), threading.Lock()


# ---------------------------------------------------------------- the game


class Table:
    """A copy's payoffs to player 1 as one 4 x 4 table, chance averaged out"""

    def __init__(s, n, k):
        s.raw = G.nudge(X.tree(n, "undecided", "neither", EPS), k)
        v = s.raw.nd["v"][s.raw.nd["k"] == 0]
        s.A = (1 - EPS) * v[:16].reshape(4, 4) + EPS * v[16:].reshape(4, 4)
        s.range = float(v.max() - v.min())
        p, q, c = X.draw(n)[0]
        s.formula = c * c * (p * p + (1 - p) ** 2) * (q * q + (1 - q) ** 2)

    def error(s, x, y):
        """NashConv over the range, for rows of strategies"""
        return ((y @ s.A.T).max(-1) - (x @ s.A).min(-1)) / s.range

    def edge(s, x, y, cut):
        """A small step dy changes player 1's regrets by (I - 1p')A dy and those the shares by (I - p1') / S1; the same back. So a pass of both turns a step into
        -loop / (S1 S2) times it, and two players in turn without a prediction are thrown out where that is above 4"""
        u, v = x > cut, y > cut
        if u.sum() < 2 or v.sum() < 2:
            return 0.0
        p, q, a = x[u] / x[u].sum(), y[v] / y[v].sum(), s.A[np.ix_(u, v)]
        P, Q = (np.eye(len(z)) - np.outer(z, np.ones(len(z))) for z in (p, q))
        return float(np.abs(np.linalg.eigvals(P @ P.T @ a @ Q @ Q.T @ a.T)).max() / 4)


# ---------------------------------------------------------------- runs


def part(job, tail):
    n, k, rule = job
    return HOME / "parts" / f"{n}-{k}-{re.sub('[^a-zA-Z]', '', rule)}.{tail}"


def clear():
    """Whether another run may start"""
    with LOCK:
        if time.time() - SEEN["at"] > 60:
            SEEN.update(at=time.time(), now=training() or 0.0)
        return SEEN["now"] <= LIMIT and SEEN["spent"] < 3600 * HOURS


def call(args):
    """Runs a binary to its end; its processor seconds"""
    p = subprocess.Popen(list(map(str, args)), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, creationflags=G.IDLE)
    said = p.communicate()[1]
    if p.returncode:
        raise RuntimeError(f"{args}: {said[-400:]}")
    cpu = X.processor(p)
    with LOCK:
        SEEN["spent"] += cpu
    return cpu


def lab(job, steps, *more):
    """One run of the lab's binary: its curve, its events as they stand, processor seconds. `more`: options, OUT standing for the run's own temporary file"""
    n, k, rule = job
    d = HOME / "raw" / f"{os.getpid()}-{threading.get_ident()}"
    d.mkdir(parents=True, exist_ok=True)
    for f in d.iterdir():
        f.unlink()
    tree = Table(n, k).raw.save(d / "g.tree")
    cpu = call([G.LAB, "run", "--games", f"file:{tree.as_posix()}", "--algos", RULES[rule], "--est", "full", "--steps", steps, "--points", 150, "--jobs", 1,
                "--events", d / "events", "--out", d / "curve", *(d / "diag" if x == "OUT" else x for x in more)])
    return pd.read_csv(d / "curve", comment="#"), (d / "events").read_text(), cpu


def long(job):
    """A run of 2 million passes, kept as a curve and its events"""
    p = part(job, "json")
    if p.exists():
        return True
    if not clear():
        return False
    curve, events, cpu = lab(job, STEPS)
    curve.to_csv(part(job, "curve.csv.gz"), index=False, compression=dict(method="gzip", mtime=0))
    part(job, "events.csv").write_text(events)
    p.write_text(json.dumps(dict(cpu=cpu)))
    return True


def restarts(job, text=None):
    """A run's restarts, in payoff units over the range: pass, kind, error, wait, work (passes and checks before this one), late"""
    e = pd.read_csv(io.StringIO(text or part(job, "events.csv").read_text()))
    end = STEPS - int((e.work - e.step).iloc[-1])                            # give or take the last check
    e = e[e.kind != "check"].reset_index(drop=True)
    e["error"] = np.select([e.kind == "average", e.kind == "extrapolated"], [e.average, e.extrapolated], e.iterate)
    assert e.kind.isin([*SETS, "reanchor"]).all() and (e.error.values[:-1] == e.anchor.values[1:]).all()
    e["error"] /= Table(*job[:2]).range
    e["wait"] = np.r_[e.step.values[1:], end] - e.step.values
    e["late"] = (e.error < LATE) & (e.error >= DONE)
    return e[["step", "work", "kind", "error", "wait", "late"]], end


def row(job):
    """A run's line in t41-runs.csv"""
    c, (e, end), r = pd.read_csv(part(job, "curve.csv.gz")), restarts(job), Table(*job[:2]).range
    a, late = c.nash_conv.values / r, e[e.late]
    ok = np.flatnonzero(a < DONE)
    last = late.iloc[-1] if len(late) else dict(step=np.nan, error=np.nan)
    return dict(zip(("draw", "copy", "rule"), job)) | dict(failed=int(a[-1] >= DONE), answer=a[-1], last=c.nash_conv_last.iloc[-1] / r, solved=c.steps[ok[0]] if len(ok) else np.nan, restarts=len(e),
                                                           late=len(late), below=int((e.error < DONE).sum()), last_late=last["step"], last_error=last["error"], end=end, range=r, cpu=json.loads(part(job, "json").read_text())["cpu"])


# ---------------------------------------------------------------- every pass after a late restart


def spans(e, end):
    """The passes to record, (first, last) for every late restart: from two before it to the end of its window or pass 60, whichever is later"""
    return [(max(1, s - 2), min(s + min(w - 1, WINDOW), end + 5)) for s, w in e.loc[e.late, ["step", "wait"]].values]


def from_diag(path, keep):
    """The passes of the set `keep` from a --diag-every 1 file: t; k, scale, pace, sum, g (t, decision, 5); regrets and next strategies (t, decision, 4)"""
    t, one, regret, sigma = [], [], [], []
    with open(path) as f:
        next(f)
        for i, line in enumerate(f):
            if i // 2 + 1 in keep:
                x = line.rstrip("\n").rsplit(",", 13)[1:]
                assert int(x[0]) == i // 2 + 1 and int(x[3]) == int(x[4]) == i % 2
                t += [int(x[0])]
                one.append(list(map(float, x[6:11])))
                regret.append(list(map(float, x[11].split(";"))))
                sigma.append(list(map(float, x[12].split(";"))))
    z = [np.array(v).reshape(-1, 2, m) for v, m in ((one, 5), (regret, 4), (sigma, 4))]
    return dict(t=np.array(t[::2]), one=z[0], regret=z[1], sigma=z[2])


def from_windows(job, e, todo):
    """The same from t21_run, which records only the passes before a few budgets, for runs whose diag file would be too large"""
    n, k, rule = job
    d = HOME / "raw" / f"{os.getpid()}-{threading.get_ident()}"
    d.mkdir(parents=True, exist_ok=True)
    whole = pd.read_csv(io.StringIO(part(job, "events.csv").read_text()))
    checks = lambda t: int((whole.work - whole.step)[whole.step >= t].min()) if (whole.step >= t).any() else int((whole.work - whole.step).iloc[-1]) + 5          # noqa: E731
    ends, size = [], 0
    for a, b in todo:                                                       # windows that touch become one
        if ends and a <= ends[-1][1] + 20:
            ends[-1][1] = max(b, ends[-1][1])
        else:
            ends.append([a, b])
        size = max(size, ends[-1][1] - ends[-1][0] + 20)
    cpu = call([X.RUN, f"file:{Table(n, k).raw.save(d / 'g.tree').as_posix()}", RULES[rule], ",".join(str(min(b + checks(b) + 1, STEPS)) for _, b in ends), size, d / "x"])
    c, x = pd.read_csv(d / "x.csv"), np.fromfile(d / "x.bin")
    turn = c.budget.ne(c.budget.shift()).cumsum().values
    z = x[(np.arange(len(c)) * 30 + turn * 24)[:, None] + np.arange(30)]     # a pass: pace[2], k[2], scale[2], played[8], instant[8], regret[8]; a budget: 3 x 8 before
    t, pace, fit, scale, instant, regret = c["pass"].values, z[:, :2], z[:, 2:4], z[:, 4:6], z[:, 14:22], z[:, 22:]
    r = X.Read(n, "undecided", "neither", EPS)
    total = np.maximum(regret, 0).reshape(-1, 2, 4).sum(2)
    out = dict(t=t, one=np.stack([fit, scale, pace, total, np.where(np.isfinite(fit), fit / total, 0.0)], 2), regret=regret.reshape(-1, 2, 4),
               sigma=r.last(t.astype(float), regret, instant, scale).reshape(-1, 2, 4))
    keep = np.isin(t, [t for a, b in todo for t in range(a, b + 1)])
    # there are no events here: the counts of restarts have to be the long run's
    steps = whole.step[whole.kind != "check"].values
    assert (c.pass_restarts.values == np.searchsorted(steps, t, side="right")).all()
    return {k: v[keep] for k, v in out.items()} | dict(same=np.array(["restarts"])), cpu


def follow(job):
    """The run again, kept as the state at the passes of `spans`"""
    p = part(job, "npz")
    if p.exists():
        return True
    if not clear():
        return False
    e, end = restarts(job)
    todo = spans(e, end)
    if not todo:
        np.savez_compressed(p, t=np.zeros(0, int), cpu=0.0, same=np.array(["none"]))
        return True
    last, clock = e[e.late].iloc[-1], time.thread_time()
    if 900 * todo[-1][1] > BIG:
        out, cpu = from_windows(job, e, todo)
    else:
        _, events, cpu = lab(job, min(STEPS, int(last["work"]) + WINDOW + 100), "--diag", "OUT", "--diag-every", 1)
        diag = HOME / "raw" / f"{os.getpid()}-{threading.get_ident()}" / "diag"
        out = from_diag(diag, {t for a, b in todo for t in range(a, b + 1)})
        diag.unlink()
        cut = lambda s: [x.split(",", 3)[3] for x in s.splitlines()[1:]]     # noqa: E731    all but the run's name
        a, b = cut(events), cut(part(job, "events.csv").read_text())
        assert a == b[:len(a)] and len(a) >= sum(int(x.split(",")[0]) <= last["step"] for x in b), job
        out["same"] = np.array(["events"])
    missing = {t for a, b in todo for t in range(a, b + 1)} - set(out["t"].tolist())
    assert all(t > end - 10 for t in missing), (job, sorted(missing)[:5])
    cpu += time.thread_time() - clock
    np.savez_compressed(p, cpu=cpu, **out)
    return True


def states(job):
    """For every restart of a run: its line of `restarts`, and for the late ones the recorded state from the pass before it to the end of the window"""
    e, end = restarts(job)
    z = dict(np.load(part(job, "npz")))
    for (_, r), a in zip(e.iterrows(), np.searchsorted(z["t"], e.step.values)):
        if not r.late:
            yield r, None
            continue
        b = int(np.searchsorted(z["t"], r.step + min(r.wait - 1, WINDOW), side="right"))
        assert z["t"][a] == r.step and (np.diff(z["t"][a - 1:b]) == 1).all()
        yield r, {k: z[k][a - 1:b] for k in ("t", "one", "regret", "sigma")}


def look(job, failed):
    """A run's lines in t41-restarts.csv.gz"""
    g, out = Table(*job[:2]), []
    for r, z in states(job):
        x = dict(zip(("draw", "copy", "rule"), job)) | dict(failed=failed, kind=r.kind, error=r.error, late=int(r.late), wait=int(r.wait), useful=0) | {"pass": int(r.step)}
        out.append(x)
        if z is None:
            continue
        s, pace, (p, q) = z["one"][:, :, 3], z["one"][:, :, 2], z["sigma"][1]
        product, seen = s.prod(1), z["sigma"][2:]
        x |= dict(before1=s[0, 0], before2=s[0, 1], before=product[0], after1=s[1, 0], after2=s[1, 1], after=product[1], pace1=pace[0, 0], pace2=pace[0, 1], window=len(seen))
        x |= dict(edge=g.edge(p, q, CUTS[0]), edge4=g.edge(p, q, CUTS[1]), formula=g.formula, stands=g.error(p, q))
        x |= dict(played1=int((p > CUTS[0]).sum()), played2=int((q > CUTS[0]).sum())) | {"4played1": int((p > CUTS[1]).sum()), "4played2": int((q > CUTS[1]).sum())}
        if len(seen):
            at, bad = 2 + int(product[2:].argmin()), g.error(seen[:, 0], seen[:, 1])
            few = (seen > CUTS[0]).sum(2).min(0)
            x |= dict(low=product[at], low_at=at - 1, low1=s[at, 0], low2=s[at, 1], worst=bad.max(), worst_at=int(bad.argmax()) + 1, fewest1=int(few[0]), fewest2=int(few[1]))
        x |= dict(under=int(x.get("low", np.inf) < x["edge"]), under4=int(x.get("low", np.inf) < x["edge4"]))
    if failed and (late := [x for x in out if x["late"]]):
        late[-1]["useful"] = 1
    return out


def read(job, rows):
    """A run's lines in t41-gain.csv.gz; `rows`: its late restarts in t41-restarts.csv.gz, by pass"""
    contrast = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2  # along i, along a, the rest: orthogonal, of length 1, and together all that adds up to 0
    out = []
    for r, z in states(job):
        if z is None:
            continue
        x = rows.loc[r.step]
        k, s = z["one"][:, :, 0], z["one"][:, :, 3]
        move = np.diff(z["sigma"], axis=0)                                   # [j]: from pass j to j + 1 of the recording, the move that the reading after pass j + 2 is about
        size = np.sqrt((move ** 2).sum(2))
        own = (np.diff(k, axis=0) * MEMORY + k[:-1])                         # k's running mean over MEMORY passes, taken apart
        for j in range(2, min(len(k), READ + 2)):
            for p in (0, 1):
                m = move[j - 2, p]
                parts = (contrast @ m) ** 2 / (m @ m) if size[j - 2, p] > 0 else [np.nan] * 3
                out.append((*job[:2], x.failed, x.useful, r.step, r.kind, x.under, j - 1, p + 1, s[j, p], k[j, p] / s[j, p], k[j, p] / s[j, p] * z["one"][j, p, 2] / z["one"][j - 1, p, 2], 4 * x.edge / s[j].prod(), own[j - 1, p] / s[j, p] if size[j - 2, p] > 1e-9 else np.nan,
                            size[j - 2, p], *parts, z["one"][j, p, 2]))
    return out


# ---------------------------------------------------------------- stages


def pool(what, f, jobs):
    """f over the jobs, side by side; whether all are done"""
    (HOME / "parts").mkdir(parents=True, exist_ok=True)
    start = time.time()
    SEEN["spent"] = before = spent()
    if (now := training() or 0.0) > 24.7:
        print(f"training at {now:.1f} s an iteration: not started")
        return False
    with ThreadPoolExecutor(min(JOBS, room())) as p:
        ok = list(p.map(f, jobs))
    print(f"{what}: {sum(ok)} of {len(jobs)}, {time.time() - start:.0f} s, {(SEEN['spent'] - before) / 3600:.3f} core-hours of the binaries new, {spent() / 3600:.3f} in all with condensing; training at {training() or 0:.1f} s", flush=True)
    if not all(ok):
        print(f"STOPPED EARLY: training {SEEN['now']:.1f} s an iteration (limit {LIMIT}), limit {HOURS} core-hours")
    return all(ok)


def spent():
    """Processor seconds of everything kept so far"""
    return sum(json.loads(p.read_text())["cpu"] for p in (HOME / "parts").glob("*.json")) + sum(float(np.load(p)["cpu"]) for p in (HOME / "parts").glob("*.npz"))


def jobs(rules=RULES):
    return list(itertools.product(DRAWS, COPIES, rules))


def save(rows, name, columns=None):
    d = pd.DataFrame(rows, columns=columns)
    d.to_csv(RESULTS / name, index=False, float_format="%.10g", compression=dict(method="gzip", mtime=0) if name.endswith("gz") else None)
    return d


def pilot():
    todo = list(itertools.product(range(1, 11), (1, 2), ["UCF", "UCF, no undo"]))
    if not pool("pilot", long, todo):
        return 1
    d = pd.read_csv(PILOT)
    d = d[d.eps == EPS]
    d[["draw", "copy"]] = d.g.str.extract(r"d(\d+)k(\d)$").astype(int).values
    t = pd.DataFrame(map(row, todo)).merge(d, on=["draw", "copy", "rule"], validate="one_to_one", suffixes=("", "_pilot"))
    t["pilot_failed"] = np.isinf(t.solved_pilot)
    print(t.groupby("rule", sort=False)[["failed", "pilot_failed"]].sum().to_string())
    c = [pd.read_csv(part(j, "curve.csv.gz")).nash_conv.values for j in todo]
    print("largest difference in the final NashConv:", max(abs(x[-1] - y) for x, y in zip(c, t.answer_end)), " runs that differ on failed:", int((t.failed != t.pilot_failed).sum()))
    three = [(6, 1, "UCF"), (2, 2, "UCF"), (3, 2, "UCF")]
    if not pool("pilot, every pass", follow, three + [(n, k, "UCF, no undo") for n, k, _ in three]):
        return 1
    for j in three + [(n, k, "UCF, no undo") for n, k, _ in three]:
        x = pd.DataFrame(look(j, 0))
        print(j, "formula %.3f" % x.formula.max())
        print(x[x.late == 1][["pass", "kind", "error", "wait", "before", "after", "pace1", "pace2", "low", "low_at", "edge", "edge4", "played1", "played2", "worst", "stands"]].tail(5).to_string(index=False, float_format="{:.3g}".format))
    return 0


def runs():
    if not pool("runs", long, jobs()):
        return 1
    d = save(map(row, jobs()), "t41-runs.csv")
    print(d.groupby("rule", sort=False)[["failed", "restarts", "late", "below", "cpu"]].sum().to_string())
    return 0


def after():
    if not pool("restarts", follow, jobs()):
        return 1
    failed = pd.read_csv(RESULTS / "t41-runs.csv").set_index(["draw", "copy", "rule"]).failed
    d = save([x for j in jobs() for x in look(j, int(failed[j]))], "t41-restarts.csv.gz")
    late = d[d.late == 1]
    four = late[(late.played1 == 4) & (late.played2 == 4)]
    print(f"{len(late)} late restarts, {len(d) - len(late)} earlier or under 1e-11; window empty at {(late.window == 0).sum()}; the edge is the formula's within {(four.edge / four.formula - 1).abs().max():.2%} where all four actions are played ({len(four)});"
          f" the restart's own error against the events': at most {(late.stands - late.error).abs().max():.1e} apart")
    print("the repeated runs are the long ones by:", pd.Series([str(np.load(part(j, 'npz'))["same"][0]) for j in jobs()]).value_counts().to_dict())
    return 0


def gain():
    d = pd.read_csv(RESULTS / "t41-restarts.csv.gz")
    d = d[(d.late == 1) & (d.rule == "UCF")]
    save([x for j, rows in d.groupby(["draw", "copy", "rule"]) for x in read(j, rows.set_index("pass"))], str(HOME / "t41-gain.csv.gz"),
         ["draw", "copy", "failed", "useful", "pass", "kind", "under", "after", "player", "sum", "g", "seen", "true", "own", "move", "usual", "event", "rest", "pace"])
    return 0


def far(job):
    """A failing run's line in t41-beyond.csv"""
    if not clear():
        return None
    e, end = restarts(job)
    r, g = e[e.late].iloc[-1], Table(*job[:2])
    z, _ = from_windows(job, e, [(r.step - 1, min(r.step + FAR, end - 10))])
    edge, t, scale, s = g.edge(*z["sigma"][1], CUTS[0]), z["t"] - r.step, z["one"][:, :, 1], z["one"][:, :, 3]
    p, bad = s.prod(1) / edge, g.error(z["sigma"][:, 0], z["sigma"][:, 1])
    first = lambda c: 1 + int(np.flatnonzero(c[1:])[0]) if c[1:].any() else None    # noqa: E731    its place in the recording
    cross, out = first((p < 1) & (t > 0)), first((bad > OUT) & (t > 0))
    x = dict(zip(("draw", "copy", "rule"), job)) | {"pass": int(r.step)} | dict(kind=r.kind, error=r.error, wait=int(r.wait), lift1=s[1, 0] / s[0, 0], lift2=s[1, 1] / s[0, 1], start=p[1],
                                                                              under=int(cross is not None and t[cross] <= WINDOW), crossed=cross and t[cross], low=p[2:].min(), out=out and t[out])
    if out:
        x |= dict(out_product=p[out], out_scale1=scale[out, 0], out_scale2=scale[out, 1])
    return x | dict(worst=bad[2:].max(), worst_at=t[2 + bad[2:].argmax()], at400=p[401], g1=z["one"][401, 0, 4], g2=z["one"][401, 1, 4], step=np.sqrt(((z["sigma"][401] - z["sigma"][400]) ** 2).sum()))


def beyond():
    d = pd.read_csv(RESULTS / "t41-runs.csv")
    rows = []
    ok = pool("beyond", lambda j: (x := far(j)) is not None and (rows.append(x) or True), [tuple(j) for j in d.loc[d.failed == 1, ["draw", "copy", "rule"]].itertuples(index=False)])
    if not ok:
        return 1
    print(save(sorted(rows, key=lambda x: (x["rule"], x["draw"], x["copy"])), "t41-beyond.csv").to_string(index=False, float_format="{:.3g}".format))
    return 0


def spread(d, hit, among=None, times=10_000):
    """'hits of all: share (5% to 95%)', the spread from resampling the 30 draws"""
    among = pd.Series(True, d.index) if among is None else among
    t = pd.DataFrame(dict(draw=d["draw"], a=(hit & among).astype(int), b=among.astype(int))).groupby("draw").sum().reindex(DRAWS, fill_value=0)
    if not t.b.sum():
        return "none"
    pick = np.random.default_rng(41).integers(0, len(t), (times, len(t)))
    with np.errstate(invalid="ignore"):
        s = t.a.values[pick].sum(1) / t.b.values[pick].sum(1)
    return f"{t.a.sum()} of {t.b.sum()}: {t.a.sum() / t.b.sum():.1%} ({np.nanquantile(s, 0.05):.1%} to {np.nanquantile(s, 0.95):.1%})"


def tables():
    r, d, g = (pd.read_csv(x) for x in (RESULTS / "t41-runs.csv", RESULTS / "t41-restarts.csv.gz", HOME / "t41-gain.csv.gz"))
    out = ["# Topic 41, first half: tables", "", "Made by `python experiments/t41_undo.py tables`; the words are explained in that script. In brackets 5% to 95% of 10,000 resamplings of the 30 draws.", ""]

    def show(title, t, form="{:.3g}".format):
        out.extend([f"## {title}", "", "```", t if isinstance(t, str) else t.to_string(float_format=form), "```", ""])
    show("P1. Failing runs of 150 a rule", "\n".join(f"{rule:13} {spread(x, x.failed == 1)}" for rule, x in r.groupby("rule", sort=False)))
    show("Failing copies (of 5) per draw", r.pivot_table(index="rule", columns="draw", values="failed", aggfunc="sum", sort=False), "{:.0f}".format)
    bad = r[r.failed == 1]
    show("Failing runs: the last late restart's pass and error, and the error at the end", bad[["draw", "copy", "rule", "last_late", "last_error", "answer", "last", "restarts", "late"]].to_string(index=False, float_format="{:.3g}".format))
    d = d[d.late == 1].copy()
    d["sets"] = d.kind.isin(SETS)
    key = ["draw", "copy"]
    lines = []
    for cut in ("under", "under4"):
        u = d[d.rule == "UCF"]
        lines.append(f"-- edge on shares above {'1e-9 (the one that counts)' if cut == 'under' else '1e-4'}")
        fails = bad[bad.rule == "UCF"].merge(u[u.useful == 1][[*key, cut, "sets"]], on=key, how="left")   # a failing run without a late restart counts against
        longest = u[u.failed == 1].sort_values("wait").groupby(key).tail(1)
        most = bad[bad.rule == "UCF"].merge(longest[[*key, cut]], on=key, how="left")
        lines.append(f"failing runs, the last useful restart               {spread(fails, fails[cut] == 1)}")
        lines.append(f"failing runs, the late restart with the longest wait {spread(most, most[cut] == 1)}")
        for name, x in (("all other late restarts of UCF", u[u.useful == 0]), ("the failing runs' other late restarts", u[(u.useful == 0) & (u.failed == 1)]), ("the solved runs' late restarts", u[u.failed == 0])):
            lines.append(f"{name:51} {spread(x, x[cut] == 1)}")
            for kind, y in (("set the strategies", x[x.sets]), ("only the average", x[~x.sets])):
                lines.append(f"    {kind:47} {spread(y, y[cut] == 1)}")
        lines.append(f"last useful restarts that set the strategies: {int((fails.sets == True).sum())}, only the average: {int((fails.sets == False).sum())}, no late restart: {int(fails.sets.isna().sum())}")   # noqa: E712
        for rule in list(RULES)[1:]:
            x = d[d.rule == rule]
            lines.append(f"{rule + ', all late restarts':51} {spread(x, x[cut] == 1)}")
    show("P2. Restarts after which the product falls below the edge", "\n".join(lines))
    d["group"] = np.select([d.useful == 1, (d.rule == "UCF") & (d.failed == 1), d.rule == "UCF"], ["UCF, last useful", "UCF, failing runs' others", "UCF, solved runs"], d.rule)
    d["low / edge"], d["lift1"], d["lift2"], d["lift"], d["after / edge"], d["shrunk"] = d.low / d.edge, d.after1 / d.before1, d.after2 / d.before2, d.after / d.before, d.after / d.edge, d.low / d.after
    q = d[d.edge > 0].groupby("group", sort=False)[["after / edge", "low / edge", "low_at", "shrunk", "lift", "worst", "error"]].quantile([0, 0.1, 0.5, 0.9, 1]).unstack()
    show("The lowest product over the edge, and what the restart did: smallest, 10%, median, 90%, largest", q.stack(0, future_stack=True))
    g["group"] = np.select([g.useful == 1, g.failed == 1], ["last useful", "failing runs' others"], "solved runs")
    g["g / true"], g["own / true"] = g.g / g.true, g.own / g.true
    x = g[g.kind.isin(SETS) & g.after.isin([1, 2, 3, 5, 10, 15, 20, 30, 40, 50, 60])]
    m = x.groupby(["group", "after"], sort=False)[["g", "seen", "true", "g / true", "own / true", "move", "usual", "event", "rest", "pace"]].median()
    m["read"] = x.groupby(["group", "after"], sort=False).own.agg(lambda v: v.notna().mean())
    m["restarts"] = x.groupby(["group", "after"], sort=False).size() / 2
    show("The gain after restarts that set the strategies: medians over restarts and both decisions (read: share of passes that moved enough to be read)", m)
    (RESULTS / "t41-tables.md").write_text("\n".join(out), encoding="utf-8", newline="\n")
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    G.idle()
    sys.exit(dict(pilot=pilot, runs=runs, restarts=after, gain=gain, beyond=beyond, tables=tables)[sys.argv[1]]())
