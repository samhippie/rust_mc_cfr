"""Topic 36: do the stuck runs on Leduc come from the few actions that keep switching on and off? (amendment 10)

    python experiments/t36_fix.py lists      which actions switch, for each game and rule            -> results/t36-fix-lists.csv
    python experiments/t36_fix.py sets       what each changed game takes away                       -> results/t36-fix-sets.csv
    python experiments/t36_fix.py check      is each changed game what it should be, and is its value the same -> results/t36-fix-check.csv
    python experiments/t36_fix.py traits     flatness, gaps and equilibrium sets, without any run    -> results/t36-fix-traits.csv
    python experiments/t36_fix.py cost       copy 1 of two games, and what the whole would cost
    python experiments/t36_fix.py runs       (= t36_runs.py fix) every run, up to 200,000 iterations -> results/t36-fix.csv.gz
    python experiments/t36_fix.py look       what still switches, and the losses in the full game    -> results/t36-fix-look.csv, t36-fix-moves.csv
    python experiments/t36_fix.py table      the tables from the stored files

LISTS. An action switches when its regret sum goes from 0 to positive or back (t36_moves: windows of 1,000 iterations from 20,000, 30,000, 40,000
and 49,000 on), in copies 1 to 3. t36_moves had pdcfr+ on `leduc:cap=1` only on copy 1, which misses infoset 28. Each rule has the list of its own runs. UCF solves `leduc:cap=1`, so there it gets R/sparse's. The classes are t36-free.csv's.

VERSIONS, for the list of a game and rule:
  nothing      the game as it is
  d            the switching actions that no equilibrium plays are cut
  f            every infoset with a switching action that all equilibria play becomes a chance move with the shares of the centre of the largest
               supports (t36_traits, `wide`); actions with share 0 disappear
  g            d and f
  c'1 to c'5   controls for f: as many infosets of the same player, where two actions or more are always played, both players come and nothing
               switches. c'1 goes through f's infosets by number and takes for each the one left over whose own reach times the others' reach is
               nearest on a log scale. c'2 to c'5: default_rng(1) to (4) over all of them, sorted by number
  c''1 to c''5 controls for d: as many never played actions that don't switch, at infosets both players come to. c''1: the smallest gaps.
               c''2 to c''5: default_rng(1) to (4) over all of them, sorted by infoset and place
Infosets are numbered as in the lab's own tree. Every payoff range is the original game's.

RUNS. Copies 1 to 5 (t36_games.nudge on the changed tree). `at10`, `at50`, `at200`: log10 of the better of the answer and the last iterate over the
range at 10,000, 50,000 and 200,000 (or where the run ended, at 1e-12). `to6`, `to9`, `to11`: first checkpoint at or below. A restart check can step
over a checkpoint, which is then read up to 5 iterations (LATE) later.

GUARD. Runs start only while the ML training goes at its normal speed (t34_runs). BESIDE=44 in the environment is an exception, off by default: while
the ML session's own matches (pokelearn.lookplay) slow the training, runs may start if its last 8 iterations have a median of at most 44 s. The user
allowed this on 2026-12-23 for the runs and the look of this script.

LOOK. A solved run is read where it ended, an unsolved one at 50,000: its last 1,000 iterations there for the switching, its last strategies for the
losses. The strategies go back into the full game: fixed infosets with their shares, cut actions at 0, and infosets that the changed game doesn't have
with the equilibrium's play (`filled`: how many). `full1`: what player 1's strategy gives up there against the best reply, compared with the game's
value, over the range; `full2` the same for player 2, and `own1`, `own2` in the changed game. NashConv is the sum of the two.
`last` is the last iterate, `answer` the run's answer. The binary doesn't write the answer out. Where it is the point of the last restart, it is
read there and must have the reported NashConv; where it is the average of the whole run, it can't be had (`answer` = average).
"""
import functools
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd

import t36_games as G
import t36_runs as R
import t36_traits as T
from t34_runs import LIMIT, LOGS, room, training

LOSING, PLAIN = R.MISTAKE.format(15, 1), R.LEDUC
THREE, COPIES, MOST, HOURS = ("UCF", "R/sparse", "pdcfr+"), range(1, 6), 200_000, 0.58      # core-hours: runs that are on their way may end after it
STARTS, WIDTH = (20_000, 30_000, 40_000, 49_000), 1000
CONTROLS = [f"c'{k}" for k in range(1, 6)] + [f"c''{k}" for k in range(1, 6)]
MAIN = ["nothing", "d", "f", "g", "c'1", "c''1"]
LATE = 5
WORK, JOBS = G.HOME / "fix", min(R.JOBS, 5)
BESIDE = float(os.environ.get("BESIDE", 0))
AT = sorted({*R.GRID, *np.round(np.geomspace(R.STEPS, MOST, 49)).astype(int).tolist()})


def room_for(limit):
    """(whether the training leaves room, its seconds an iteration): the usual guard at `limit`, or the exception BESIDE (see GUARD)"""
    now = training() or 0.0
    if now <= limit or not BESIDE:
        return now <= limit, now
    look = "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe' and CommandLine like '%pokelearn.lookplay%'\").Count"
    if int(subprocess.run(["pwsh", "-NoProfile", "-Command", look], capture_output=True, text=True, creationflags=G.IDLE).stdout or 0) == 0:
        return False, now
    slow = []
    for p in LOGS.glob("*/log.jsonl"):
        if time.time() - p.stat().st_mtime < 300:
            slow.append(np.median(np.diff([json.loads(x)["secs"] for x in p.read_text(encoding="utf-8").splitlines()[-9:]])))
    return max(slow) <= BESIDE, float(max(slow))


def clear():
    """Whether another run may start: R.clear with the exception"""
    if not BESIDE:
        return R.clear(HOURS)
    with R.LOCK:
        if time.time() - R.SEEN["at"] > 60:
            ok, now = room_for(LIMIT)
            R.SEEN.update(at=time.time(), now=now, ok=ok)
        return R.SEEN["ok"] and R.SEEN["spent"] < 3600 * HOURS


def lab(*a):
    start = time.time()
    p = subprocess.run([R.LAB, *map(str, a)], capture_output=True, text=True, creationflags=G.IDLE)
    if p.returncode:
        raise RuntimeError(p.stderr[-400:])
    with R.LOCK:
        R.SEEN["spent"] += time.time() - start
    return time.time() - start


def folder():
    d = WORK / G.temp("x").stem
    d.mkdir(parents=True, exist_ok=True)
    return d


def empty(d):
    for f in d.iterdir():
        f.unlink()
    d.rmdir()


def cycle(f, rule, n, w, d):
    """Iterations n - w + 1 to n on the tree file f: which regret sums are above 0 after each, the strategies the next one plays (as in
    t36_traits.from_cycle), and the lab's seconds"""
    s = lab("cycle", "--jobs", 1, "--games", f"file:{f}", "--algos", R.RULES.get(rule, rule), "--steps", n - w, "--window", w, "--out", d / "w.csv")
    a, i = pd.read_csv(d / "w.csv", usecols=["step", "infoset", "instant", "regret"]), pd.read_csv(d / "w.infosets.csv", usecols=["step", "scale"])
    inf = a.infoset.values.reshape(w, -1)[0]
    up, t = np.maximum(a.regret.values.reshape(w, -1), 0.0), a.step.values.reshape(w, -1)[:, :1] ** 2.3
    v = np.maximum(up * (t / (t + 1.0)) + i.scale.values.reshape(w, -1)[:, inf] * a.instant.values.reshape(w, -1), 0.0)
    tot = np.add.reduceat(v, np.flatnonzero(np.r_[True, inf[1:] != inf[:-1]]), axis=1)[:, inf]
    return up > 0, np.where(tot > 0, v / np.where(tot > 0, tot, 1.0), 1.0 / np.bincount(inf)[inf]), s


def names(raw):
    """[(the lab's infoset, letter)] of a tree's actions in file order"""
    return [(int(i), a) for i, acts in zip(raw.ids, raw.acts) for a in acts]


# ---------------------------------------------------------------- the equilibrium and the lists


@functools.lru_cache(maxsize=4)
def wide(game):
    """The unchanged game: its tree for t36_traits, the centre of the largest supports, and a table of all actions"""
    raw, d = G.base(game), folder()
    g = T.Tree(raw.save(d / "game.tree"), d)
    empty(d)
    on, plans, _ = T.settle(g)
    rows = []
    for p in (0, 1):
        a = g.side[p]
        reach, lost, share = g.reach(p, plans[1 - p]), g.loss(p, plans[1 - p]) / raw.range, a.behaviour(plans[p], a.uniform())
        for q in range(1, a.n):
            k = a.seq_inf[q]
            i, own = a.ids[k], plans[p][a.parent[k]]
            rows.append(dict(game=game, infoset=int(raw.ids[i]), action=raw.acts[i][q - a.start[k]], player=p + 1, where=G.spoken(raw.labels[i]), on=bool(on[p][q]), share=share[q], own=own, others=reach[k],
                             met=bool(on[p][a.parent[k]] and reach[k] > 0), gap=0.0 if on[p][q] else lost[q] / reach[k] if reach[k] > 0 else np.nan))
    t = pd.DataFrame(rows)
    f = pd.read_csv(R.RESULTS / "t36-free.csv")
    f = f[f.game == game].set_index(["infoset", "action"])["class"]
    known = [f.get((i, a)) for i, a in zip(t.infoset, t.action)]
    # the file has all free actions, so what is played and isn't there is always played
    t["cls"] = [k or ("always played" if o else "never played" if x > 0 else "not reached by its player") for k, o, x in zip(known, t.on, t.own)]
    t["listed"] = [k is not None for k in known]
    assert ((t.cls == "never played") <= ~t.on).all() and (t.on <= t.cls.isin(["always played", "free"])).all()
    return g, plans, t.sort_values(["infoset", "action"], kind="stable").reset_index(drop=True)


def flips(job):
    game, rule, copy, start = job
    p = G.HOME / "parts" / f"fix-list-{hashlib.sha256(repr(job).encode()).hexdigest()[:20]}.json"
    if p.exists():
        return json.loads(p.read_text())
    if not R.clear(HOURS):
        raise SystemExit("stopped: the training or the limit")
    raw, d = G.nudge(G.base(game), copy), folder()
    up, _, s = cycle(raw.save(d / "game.tree"), rule, start + WIDTH, WIDTH, d)
    empty(d)
    n = (up[1:] != up[:-1]).sum(0)
    out = dict(rows=[dict(game=game, rule=rule, copy=copy, start=start, infoset=i, action=a, flips=int(x)) for (i, a), x in zip(names(raw), n) if x], seconds=s)
    keep(p, out)
    return out


def lists():
    old = pd.read_csv(R.RESULTS / "t36-moves.csv.gz")
    old = old[old.game.isin([LOSING, PLAIN])]
    todo = [(LOSING, r, k, s) for r in THREE[1:] for k in (1, 2, 3) for s in STARTS] + [(PLAIN, "pdcfr+", k, s) for k in (2, 3) for s in STARTS]
    with ThreadPoolExecutor(min(JOBS, room())) as pool:
        got = list(pool.map(flips, [(LOSING, "UCF", 1, 49_000), *todo]))
    known = old[(old.game == LOSING) & (old.rule == "UCF") & (old["copy"] == 1) & (old.start == 49_000)]
    print("the window of t36_moves again (UCF, copy 1, 49,000): the same flips", {(r["infoset"], r["action"]): r["flips"] for r in got[0]["rows"]} == {(i, a): n for i, a, n in zip(known.infoset, known.action, known.flips)})
    new = pd.DataFrame([r for x in got[1:] for r in x["rows"]])
    d = pd.concat([old[["game", "rule", "copy", "start", "infoset", "action", "flips"]], new], ignore_index=True)
    t = d.groupby(["game", "rule", "infoset", "action"], as_index=False).agg(flips=("flips", "sum"), windows=("flips", "size"))
    out = pd.concat([x.merge(wide(g)[2], on=["game", "infoset", "action"]) for g, x in t.groupby("game", sort=False)])
    assert len(out) == len(t)
    out.to_csv(R.RESULTS / "t36-fix-lists.csv", index=False)
    print(out.drop(columns=["on", "met"]).sort_values(["game", "rule", "flips"], ascending=[True, True, False]).to_string(index=False))
    print(f"{sum(x['seconds'] for x in got) / 3600:.3f} core-hours. Not in t36-free.csv: {[tuple(x) for x in out[~out.listed][['game', 'rule', 'infoset', 'action', 'gap']].values]}")
    return 0


def switching(game, rule):
    d = pd.read_csv(R.RESULTS / "t36-fix-lists.csv")
    return d[(d.game == game) & (d.rule == ("R/sparse" if game == PLAIN and rule == "UCF" else rule))]


# ---------------------------------------------------------------- the sets


def spots(game, rule):
    """{version: (infosets to fix, [(infoset, letter)] to cut)}"""
    s, t = switching(game, rule), wide(game)[2]
    assert set(s.cls) <= {"always played", "never played"} and s.met.all()
    cut = sorted((i, a) for i, a, c in zip(s.infoset, s.action, s.cls) if c == "never played")
    fix = sorted(set(s.infoset[s.cls == "always played"]))
    out = {"nothing": ([], []), "d": ([], cut), "f": (fix, []), "g": (fix, cut)}
    # controls for f
    by = t.groupby("infoset")
    rest = by.agg(player=("player", "first"), always=("cls", lambda c: (c == "always played").sum()), met=("met", "all"), size=("own", lambda x: x.iloc[0]), other=("others", "first"))
    size = rest["size"] * rest.other
    may = {p: [i for i in rest.index if rest.player[i] == p and rest.always[i] >= 2 and rest.met[i] and i not in set(s.infoset)] for p in (1, 2)}
    left, near = {p: list(x) for p, x in may.items()}, []
    for i in fix:
        pool = left[rest.player[i]]
        assert pool, f"{game}, {rule}: not enough infosets for the control"
        near.append(min(pool, key=lambda k: abs(math.log(size[k] / size[i]))))
        pool.remove(near[-1])
    out["c'1"] = (near, [])
    for k in range(1, 5):
        rng = np.random.default_rng(k)
        out[f"c'{k + 1}"] = (sorted(int(i) for p in (1, 2) if (n := sum(rest.player[i] == p for i in fix)) for i in rng.choice(may[p], n, replace=False)), [])
    # controls for d
    order = {(i, a): j for i, acts in zip(G.base(game).ids.tolist(), G.base(game).acts) for j, a in enumerate(acts)}
    never = t[(t.cls == "never played") & t.met & ~pd.Series(list(zip(t.infoset, t.action)), index=t.index).isin(list(zip(s.infoset, s.action)))]
    pool = sorted(zip(never.infoset, never.action), key=lambda x: (x[0], order[x]))
    out["c''1"] = ([], sorted(tuple(x) for x in never.sort_values("gap")[["infoset", "action"]].values[:len(cut)]))
    for k in range(1, 5):
        out[f"c''{k + 1}"] = ([], sorted(pool[j] for j in np.random.default_rng(k).choice(len(pool), len(cut), replace=False)))
    return out, {p: len(x) for p, x in may.items()}, len(pool)


def sets():
    rows = []
    for game in (LOSING, PLAIN):
        t = wide(game)[2].set_index(["infoset", "action"])
        for rule in THREE:
            v, may, pool = spots(game, rule)
            f, cut = v["g"]
            print(f"\n{game}, {rule}: {len(f)} infosets to fix, {len(cut)} actions to cut; to draw from: {may[1]} and {may[2]} infosets of player 1 and 2, {pool} actions")
            for name, (fix, gone) in v.items():
                for n, i in enumerate(fix):
                    x = t.loc[i]
                    rows.append(dict(game=game, rule=rule, version=name, does="fix", infoset=i, action="".join(x.index[x.share > 0]), player=x.player.iloc[0], where=x["where"].iloc[0],
                                     shares=" ".join(repr(float(s)) for s in x.share[x.share > 0]), own=x.own.iloc[0], others=x.others.iloc[0], for_=f[n] if name == "c'1" else None))
                for i, a in gone:
                    x = t.loc[(i, a)]
                    rows.append(dict(game=game, rule=rule, version=name, does="cut", infoset=i, action=a, player=x.player, where=x["where"], own=x.own, others=x.others, gap=x.gap))
                if name not in ("nothing", "g"):
                    print(f"  {name:5s}", "; ".join([f"fix {i} ({t.loc[i]['where'].iloc[0]})" for i in fix] + [f"cut {a} of {i} ({t.loc[(i, a), 'where']}, gap {t.loc[(i, a), 'gap']:.2g})" for i, a in gone]))
    d = pd.DataFrame(rows)
    d["product"] = d.own * d.others
    d.to_csv(R.RESULTS / "t36-fix-sets.csv", index=False)
    print("\nthe matched infosets\n" + d[d.version == "c'1"][["game", "rule", "for_", "infoset", "product"]].assign(aim=lambda x: [d[(d.version == "f") & (d.game == g) & (d.infoset == i)]["product"].iloc[0] for g, i in zip(x.game, x.for_)]).to_string(index=False))
    return 0


@functools.lru_cache(maxsize=16)
def stored(game, rule):
    """{version: (fixed infosets, cut actions)} from the file"""
    d = pd.read_csv(R.RESULTS / "t36-fix-sets.csv")
    d = d[(d.game == game) & (d.rule == rule)]
    return {"nothing": ((), ())} | {v: (tuple(x.infoset[x.does == "fix"].tolist()), tuple(zip(x.infoset[x.does == "cut"].tolist(), x.action[x.does == "cut"]))) for v, x in d.groupby("version", sort=False)}


# ---------------------------------------------------------------- the changed games


def played(game, i):
    """{letter: share} at an infoset, without the zeros"""
    t = wide(game)[2]
    x = t[(t.infoset == i) & (t.share > 0)]
    total = math.fsum(x.share)
    return {a: s / total for a, s in zip(x.action, x.share)}


def settled(t, shares):
    """The tree with chance playing the infosets in `shares`"""
    if t.k > 1 and t.i in shares:
        here = [(q, y) for a, y in zip(t.names, t.kids) if (q := shares[t.i].get(a))]
        return G.Node(1, kids=[settled(y, shares) for _, y in here], p=[q for q, _ in here], names=[str(j) for j in range(len(here))])
    return t.but(kids=[settled(x, shares) for x in t.kids])


@functools.lru_cache(maxsize=128)
def built(game, fix, gone):
    w, gone = G.walked(game), set(gone)
    t = G.cut(w.root, lambda t, name: t.k > 1 and (t.i, name) in gone) if gone else w.root
    return G.flat(G.fold(settled(t, {i: played(game, i) for i in fix})), w.range, w.labels)


class Back:
    """Strategies of a changed game in the full one"""

    def __init__(s, game, fix, gone, g, raw):
        s.full, mid, _ = wide(game)
        s.g, s.value, s.range, s.filled = g, float(mid[0] @ (s.full.A @ mid[1])), raw.range, 0
        has, base = {int(i): (k, acts) for k, (i, acts) in enumerate(zip(raw.ids, raw.acts))}, G.base(game)
        s.source, s.given = [], []
        for p in (0, 1):
            a, b = s.full.side[p], g.side[p]
            own, src, val = a.behaviour(mid[p], a.uniform()), np.full(a.n, -1), np.zeros(a.n)
            for k in range(a.m):
                i = int(base.ids[a.ids[k]])
                q = np.arange(a.start[k], a.start[k] + a.lens[k])
                letters = base.acts[a.ids[k]]
                if i in fix:
                    val[q] = [played(game, i).get(x, 0.0) for x in letters]
                elif i in has:
                    j, acts = has[i]
                    src[q] = [b.start[b.where[j]] + acts.index(x) if x in acts else -1 for x in letters]
                else:
                    val[q] = own[q]
                    s.filled += 1
            s.source.append(src), s.given.append(val)

    def lift(s, sigma):
        """Both players' plans in the full game from their strategies in the changed one"""
        return [a.plan(np.r_[1.0, np.where(src >= 0, x[src], val)[1:]]) for a, src, val, x in zip(s.full.side, s.source, s.given, sigma)]

    def losses(s, g, plans):
        """What each player's plan gives up against the best reply in g, over the range"""
        best = [float(g.side[p].values(g.gradient(p, plans[1 - p]))[0][0]) for p in (0, 1)]                # sequence 0: the best reply's value
        return (best[1] + s.value) / s.range, (best[0] - s.value) / s.range


def distinct():
    """[(game, fixed, cut, [rule: version])] of all trees that are needed"""
    out = {}
    for game in (LOSING, PLAIN):
        for rule in THREE:
            for v, (fix, gone) in stored(game, rule).items():
                if v in MAIN or rule == "UCF":
                    out.setdefault((game, tuple(sorted(fix)), gone), []).append(f"{rule}: {v}")
    return [(*k, " | ".join(v)) for k, v in out.items()]


def opened(game, fix, gone):
    raw, d = built(game, fix, gone), folder()
    g = T.Tree(raw.save(d / "game.tree"), d)
    empty(d)
    return raw, g


def test(job):
    """One tree against the unchanged game"""
    game, fix, gone, used = job
    G.idle()
    raw, g = opened(game, fix, gone)
    full, mid, t = wide(game)
    b = Back(game, fix, gone, g, raw)
    at = {x: j for j, x in enumerate(names(raw))}
    # the unchanged game's equilibrium in the changed one
    share, first = {(i, a): s for i, a, s in zip(t.infoset, t.action, t.share)}, np.cumsum([len(x) for x in raw.acts]) - [len(x) for x in raw.acts]
    old = []
    for a in g.side:
        sigma = np.ones(a.n)
        for k in range(a.m):
            acts = raw.acts[a.ids[k]]
            v = np.array([share[int(raw.ids[a.ids[k]]), x] for x in acts])
            sigma[a.start[k]:a.start[k] + a.lens[k]] = v / v.sum() if v.sum() > 0 else 1 / len(acts)
        old.append(a.plan(sigma))
    own = b.losses(g, old)
    # random strategies must be worth the same in both games
    rng, off = np.random.default_rng(36), 0.0
    for _ in range(20):
        s = [np.r_[1.0, a.behaviour(np.r_[1.0, rng.exponential(size=a.n - 1)], a.uniform())[1:]] for a in g.side]
        x, y = [a.plan(z) for a, z in zip(g.side, s)], b.lift(s)
        off = max(off, abs(x[0] @ (g.A @ x[1]) - y[0] @ (full.A @ y[1])) / raw.range)
    on, new, _ = T.settle(g)
    left = {i for i, _ in names(raw)}
    assert not left & set(fix) and not set(at) & set(gone)
    d = folder()
    lab("info", f"file:{raw.save(d / 'game.tree')}")
    empty(d)
    return dict(game=game, used=used, fixed=len(fix), cut=len(gone), nodes=len(raw.nd), infosets=len(raw.who), sequences=raw.sequences(), filled=b.filled,
                chance=max(abs(raw.pr[raw.at[x]:raw.at[x + 1]].sum() - 1) for x in np.flatnonzero(raw.nd["k"] == 1)), value=float(new[0] @ (g.A @ new[1]) - b.value) / raw.range, old_nc=g.nash_conv(old) * g.range / raw.range, old1=own[0], old2=own[1],
                worth=off, new_nc=g.nash_conv(new) * g.range / raw.range)


def check():
    with ProcessPoolExecutor(2) as pool:
        d = pd.DataFrame(pool.map(test, distinct()))
    d.to_csv(R.RESULTS / "t36-fix-check.csv", index=False)
    print(d.drop(columns=["used"]).to_string(float_format=lambda v: f"{v:.2g}"))
    print(f"{len(d)} trees, all read by the lab's binary. Largest: chance sum off by {d.chance.max():.1e}, value moved by {d.value.abs().max():.1e}, NashConv of the old equilibrium {d.old_nc.max():.1e}, "
          f"random strategies' payoffs apart by {d.worth.max():.1e} (all but the first over the range)")
    return 0


def measure(job):
    game, fix, gone, used = job
    G.idle()
    raw, g = opened(game, fix, gone)
    on, plans, _ = T.settle(g)
    q = T.flatness(g, on, plans, [np.ones(a.m) for a in g.side], raw.range) | T.gaps(g, on, plans, raw.range) | T.rest(g, on, plans)
    return dict(game=game, used=used, infosets1=g.side[0].m, infosets2=g.side[1].m, seqs1=g.side[0].n - 1, seqs2=g.side[1].n - 1) | {k: v for k, v in q.items() if not k.startswith("F3")}


def traits():
    with ProcessPoolExecutor(2) as pool:
        d = pd.DataFrame(pool.map(measure, distinct()))
    d.to_csv(R.RESULTS / "t36-fix-traits.csv", index=False)
    print(d[["game", "used", "infosets1", "infosets2", "played1", "played2", "dim1", "dim2", "F1", "F2", "F1_kept", "F1_unclear", "F2_unclear", "gap", "share", "ties", "nc"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    return 0


# ---------------------------------------------------------------- runs


def jobs():
    main = [(g, r, v, k) for g in (LOSING, PLAIN) for r in THREE for v in MAIN for k in COPIES]
    return main + [(g, "UCF", v, k) for g in (LOSING, PLAIN) for v in CONTROLS if v not in MAIN for k in COPIES]


def part(j, kind="run"):
    game, rule, version, copy = j
    fix, gone = stored(game, rule)[version]
    return G.HOME / "parts" / f"fix-{kind}-{hashlib.sha256(repr((game, sorted(fix), sorted(gone), rule, copy)).encode()).hexdigest()[:20]}.json"


def keep(p, d):
    p.with_suffix(".new").write_text(json.dumps(d))
    p.with_suffix(".new").replace(p)


def iterations(events, work):
    """(iterations played when the run's work was `work`, the iteration of the last restart until then or 0): restart checks count as work
    (t36_traits.ending)"""
    e = events[events.work <= work]
    if not len(e):
        return work, 0
    x, last = e.iloc[-1], e[e.kind != "check"].step
    return work - int(x.work - x.step) - int(np.isfinite(x.average)) - int(np.isfinite(x.extrapolated)) - int(x.kind != "check"), int(last.iloc[-1]) if len(last) else 0


def run(j):
    p = part(j)
    if not p.exists():
        if not clear():
            return False
        game, rule, version, copy = j
        raw, d = G.nudge(built(game, *stored(game, rule)[version]), copy), folder()
        s = lab("run", "--jobs", 1, "--games", f"file:{raw.save(d / 'game.tree')}", "--algos", R.RULES.get(rule, rule), "--est", "full", "--steps", MOST, "--at", ",".join(map(str, AT)), "--stop", repr(1e-12 * raw.range),
                "--out", d / "curve.csv", "--events", d / "events.csv")
        c, e = pd.read_csv(d / "curve.csv", comment="#").sort_values("steps"), pd.read_csv(d / "events.csv")
        empty(d)
        t = {w: iterations(e, w) for w in {int(c.steps.iloc[-1]), int(c.steps[c.steps <= R.STEPS + LATE].iloc[-1])}}
        keep(p, dict(steps=c.steps.tolist(), answer=(c.nash_conv / raw.range).tolist(), last=(c.nash_conv_last / raw.range).tolist(), at=[[w, *x] for w, x in t.items()], seconds=s))
    return True


def batch(what, fn, todo):
    """fn over the jobs whose part isn't there; False if it had to stop"""
    (G.HOME / "parts").mkdir(parents=True, exist_ok=True)
    ok, now = room_for(24.7)
    if not ok:
        print(f"training at {now:.1f} s an iteration: not started")
        return False
    # what the parts have cost so far counts
    print(f"training at {now:.1f} s an iteration{', beside the matches' if now > 24.7 else ''}")
    R.SEEN["spent"] = before = sum(json.loads(q.read_text())["seconds"] for q in (G.HOME / "parts").glob("fix-*.json"))
    start = time.time()
    with ThreadPoolExecutor(JOBS if BESIDE else min(JOBS, room())) as pool:
        ok = list(pool.map(fn, todo))
    print(f"{what}: {sum(ok)} of {len(todo)}, {time.time() - start:.0f} s, {(R.SEEN['spent'] - before) / 3600:.3f} core-hours new, {R.SEEN['spent'] / 3600:.3f} in all; training at {training() or 0:.1f} s", flush=True)
    return all(ok)


def cost():
    todo = [j for j in jobs() if j[3] == 1 and j[2] in ("nothing", "g", "c'1")]
    if not batch("cost", run, todo):
        return 1
    s = pd.DataFrame([dict(zip(("game", "rule", "version"), j)) | dict(seconds=json.loads(part(j).read_text())["seconds"]) for j in todo])
    print(s.pivot(index=["game", "rule"], columns="version", values="seconds").round(1).to_string())
    each = s.groupby(["game", "rule"]).seconds.max()
    most, mean = (sum(x[j[0], j[1]] for j in jobs()) / 3600 for x in (each, s.groupby(["game", "rule"]).seconds.mean()))
    print(f"{len(jobs())} runs: {mean:.2f} core-hours at the mean of these, {most:.2f} at the slowest version's time; `look` adds up to a quarter of the stuck ones' time")
    return 0


def rows():
    out = []
    for j in jobs():
        if part(j).exists():
            c = json.loads(part(j).read_text())
            steps, both = np.array(c["steps"]), np.log10(np.maximum(np.minimum(c["answer"], c["last"]), 1e-16))
            r = dict(zip(("game", "rule", "version", "copy"), j)) | {f"at{n // 1000}": both[steps <= n + LATE][-1] for n in (10_000, 50_000, 200_000)}
            for k in (6, 9, 11):
                r[f"to{k}"] = steps[both <= -k][0] if (both <= -k).any() else np.nan
            out.append(r | dict(steps=steps[-1], last=math.log10(max(c["last"][-1], 1e-16)), answer=math.log10(max(c["answer"][-1], 1e-16)), seconds=c["seconds"]))
    return pd.DataFrame(out)


def runs():
    ok = batch("runs", run, jobs())
    d = rows()
    d.to_csv(R.RESULTS / "t36-fix.csv.gz", index=False)
    if not ok:
        print(f"STOPPED EARLY: {len(d)} of {len(jobs())} runs are there")
    return table() or (0 if ok else 1)


def look(j):
    p = part(j, "look")
    if not p.exists():
        if not clear():
            return False
        game, rule, version, copy = j
        fix, gone = stored(game, rule)[version]
        c, before = json.loads(part(j).read_text()), 0.0
        steps, last, answer = np.array(c["steps"]), np.array(c["last"]), np.array(c["answer"])
        stuck = min(last.min(), answer.min()) > 1e-11
        work = int(steps[steps <= R.STEPS + LATE][-1]) if stuck else int(steps[-1])
        n, restart = next((n, r) for w, n, r in c["at"] if w == work)
        raw, g = opened(game, fix, gone)
        mine, d = G.nudge(raw, copy), folder()
        f = mine.save(d / "game.tree")
        up, sigma, before = cycle(f, rule, n, WIDTH if stuck else min(n - 1, 1) or 1, d) if n > 1 else cycle(f, rule, 2, 1, d)
        point = None
        if restart > n - len(sigma):
            point = sigma[restart - n - 1]
        elif restart > 1:
            _, x, s = cycle(f, rule, restart, 1, d)
            point, before = x[0], before + s
        empty(d)
        lens = np.array([len(x) for x in raw.acts])
        first, b = np.cumsum(lens) - lens, Back(game, fix, gone, g, raw)
        out = dict(stuck=bool(stuck), work=work, iterations=n, restart=restart, filled=b.filled, seconds=before, flips=[])
        at = int(np.flatnonzero(steps == work)[0])

        def score(s, want, name):
            """The four losses of a strategy in file order, if it has the NashConv the run reported"""
            sides = [np.r_[1.0, s[np.repeat(first[a.ids] - a.start, a.lens) + np.arange(1, a.n)]] for a in g.side]
            x = [a.plan(z) for a, z in zip(g.side, sides)]
            own, whole = b.losses(g, x), b.losses(b.full, b.lift(sides))
            ok = abs(sum(own) - want) <= 3e-13 + 1e-6 * want
            return ok, {f"{name}_{k}": v for k, v in zip(("own1", "own2", "full1", "full2"), (*own, *whole))}
        ok, r = score(sigma[-1], last[at], "last")
        assert ok, (j, r, last[at])
        out |= r
        out["answer_is"] = "average"
        if point is not None:
            ok, r = score(point, answer[at], "answer")
            if ok:
                out |= r | dict(answer_is="restart")
        out["answer_nc"], out["last_nc"] = answer[at], last[at]
        if stuck:
            k = (up[1:] != up[:-1]).sum(0)
            out["changed"] = float((up[1:] != up[:-1]).any(1).mean())
            out["flips"] = [(i, a, int(m)) for (i, a), m in zip(names(raw), k) if m]
        keep(p, out)
    return True


def looks():
    todo = [j for j in jobs() if part(j).exists()]
    ok = batch("look", look, todo)
    a, b = [], []
    for j in todo:
        if part(j, "look").exists():
            r, key = json.loads(part(j, "look").read_text()), dict(zip(("game", "rule", "version", "copy"), j))
            for i, x, m in r.pop("flips"):
                b.append(key | dict(infoset=i, action=x, flips=m))
            a.append(key | r)
    pd.DataFrame(a).to_csv(R.RESULTS / "t36-fix-look.csv", index=False)
    m = pd.DataFrame(b).merge(pd.concat(wide(g)[2] for g in (LOSING, PLAIN))[["game", "infoset", "action", "where", "cls", "gap"]], on=["game", "infoset", "action"])
    own = pd.concat(switching(g, r).assign(rule=r) for g in (LOSING, PLAIN) for r in THREE)[["game", "rule", "infoset", "action"]].assign(on_list=True)
    m.merge(own, how="left", on=["game", "rule", "infoset", "action"]).assign(on_list=lambda x: x.on_list.notna()).to_csv(R.RESULTS / "t36-fix-moves.csv", index=False)
    return table() or (0 if ok else 1)


def table():
    d = pd.read_csv(R.RESULTS / "t36-fix.csv.gz")
    order = pd.CategoricalDtype([*MAIN[:4], *CONTROLS], ordered=True)
    d["version"] = d.version.astype(order)
    middle = lambda x: x.fillna(np.inf).median()                           # noqa: E731
    t = d.groupby(["game", "rule", "version"], observed=True).agg(runs=("copy", "size"), by10=("to11", lambda x: (x <= 10_000 + LATE).sum()), by50=("to11", lambda x: (x <= 50_000 + LATE).sum()), by200=("to11", lambda x: x.notna().sum()),
                                                                  at10=("at10", "median"), at50=("at50", "median"), at200=("at200", "median"), to6=("to6", middle), to9=("to9", middle), to11=("to11", middle), seconds=("seconds", "mean"))
    print(t.round(2).to_string())
    f = R.RESULTS / "t36-fix-look.csv"
    if f.exists():
        x, m = pd.read_csv(f), pd.read_csv(R.RESULTS / "t36-fix-moves.csv")
        for y in (x, m):
            y["version"] = y.version.astype(order)
        s = x[~x.stuck]
        for name in ("last", "answer"):
            y = s if name == "last" else s[s.answer_is == "restart"]
            print(f"\nsolved runs, losses over the range, the largest of the copies: {name}\n" + y.groupby(["game", "rule", "version"], observed=True)[[f"{name}_{k}" for k in ("own1", "own2", "full1", "full2")]].max().assign(runs=y.groupby(["game", "rule", "version"], observed=True).size()).to_string(float_format=lambda v: f"{v:.1e}"))
        s = x[x.stuck]
        print("\nstuck runs at 50,000: medians\n" + s.groupby(["game", "rule", "version"], observed=True)[["changed", "last_own1", "last_own2", "last_full1", "last_full2"]].median().assign(runs=s.groupby(["game", "rule", "version"], observed=True).size(), restart_answers=s.groupby(["game", "rule", "version"], observed=True).answer_is.agg(lambda q: (q == "restart").sum())).to_string(float_format=lambda v: f"{v:.2g}"))
        print("\nwhat still switches in their last 1,000 iterations: mean flips a stuck run")
        n = s.groupby(["game", "rule", "version"], observed=True).size()
        for key, y in m.groupby(["game", "rule", "version"], observed=True):
            z = y.groupby(["infoset", "action", "where", "cls", "on_list"]).flips.sum().sort_values(ascending=False) / n[key]
            print(*key, f"({n[key]} runs):", "; ".join(f"{i}{a} [{w}, {c}{'' if o else ', NEW'}] {v:.0f}" for (i, a, w, c, o), v in z.head(6).items()), f"... {len(z)} in all" if len(z) > 6 else "")
    return 0


if __name__ == "__main__":
    G.idle()
    stages = dict(lists=lists, sets=sets, check=check, traits=traits, cost=cost, runs=runs, look=looks, table=table)
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    if sys.argv[1] == "lists" and (now := training() or 0.0) > 24.7:
        sys.exit(f"training at {now:.1f} s an iteration: not started")
    sys.exit(stages[sys.argv[1]]())
