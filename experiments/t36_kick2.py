"""Topic 36, P11 and P12: the kick at the other end of the coupling and on signal, and the map after every kick (amendments 24 to 26)

    python experiments/t36_kick2.py factors   P12: F* for ENDS4 on both Leduc games                        -> results/t36-kick2-factors.csv
    python experiments/t36_kick2.py twins     P11: signal's twins and which infosets change before the kick -> results/t36-kick2-lists.csv
    python experiments/t36_kick2.py lists     P11: F* for these infosets                                    -> results/t36-kick2-stars.csv
    python experiments/t36_kick2.py before    P11: the map of the window F* is read from, and with infoset 437 kicked too -> results/t36-kick2-before.csv
    python experiments/t36_kick2.py sets      P11: the chosen infosets and the controls                     -> results/t36-kick2-sets.csv
    python experiments/t36_kick2.py runs      the kicked runs -> results/t36-kick2.csv, t36-kick2-windows.csv, t36-kick2-moves.csv, t36-kick2-curve.csv.gz
    python experiments/t36_kick2.py map       the last 300 passes of all kicked runs and twins, t36_kick's too -> results/t36-kick2-map.csv
    python experiments/t36_kick2.py table     the tables from the stored files
    python experiments/t36_kick2.py check     signal's runs against `lab`, their twins and t36_traits, half a minute -> results/t36-kick2-check.txt

Everything is as in t36_kick (kick times, readings, windows, the program), under pdcfr+ only. F* is t36_map.critical's `star` on the run's own last 300 passes before the kick,
the dose 3 F*. Without an F* there is no kick.

LEDUC. The infosets ENDS4 of player 1; (f)'s are watched, and the twins are t36_kick's.
SIGNAL. *Changing*: an action whose regret sum or played share goes from 0 to positive or back in at least LEAST of the 1,000 iterations before the kick in that run's twin.
  needed    the infosets where a changing action is played in every equilibrium (`cls` of t36_fix.wide: t36-free.csv has the free ones and those on the lists; what is
            played at the largest supports and isn't in it is always played)
  any       all infosets with a changing action, taken if there is no F* for the first list
The changing actions at the chosen infosets are watched, in all versions of that copy; `all_*` watches every action there.
  strong    the chosen infosets times 3 F*
  c1        as many of the same players, times 3 F*, the total distance in own reach times the others' (log scale, at the mean strategies of the 300 passes
            before the kick) as small as possible. To draw from: infosets without a changing action, reached by both at the centre of the largest supports,
            with two played actions or more there. (t36_fix's controls had two always played ones or more; that leaves too few here)
  c2, c3    as many of the same players at random from the same (default_rng(1), default_rng(2))

Parts are in F:/claude-hdd-scratch/rust_mc_cfr-lab/t36/kick2. HOURS counts processor time: the runs' and the map's; for F* and `before` the clock time of their process, which is more.
"""
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd

import t36_fix as F
import t36_games as G
import t36_kick as K
import t36_map as M
import t36_runs as R
from t34_runs import room, training

HOME, JOBS, HOURS = G.HOME / "kick2", min(6, int(os.environ.get("JOBS", 4))), 0.145
ENDS4, LEAST, RULE = (2, 6, 82, 104), 10, "pdcfr+"
SHORT = {F.PLAIN: "plain", F.LOSING: "losing", R.SIGNAL: "signal"}
VERSIONS = ["nothing", "strong", "c1", "c2", "c3"]


def spent():
    """Seconds of all parts of this round so far, t36_end's too"""
    return sum(K.value(p, "cpu") for p in (HOME / "parts").glob("*.npz")) + sum(json.loads(p.read_text())["cpu"] for d in (HOME / "star", HOME / "map", G.HOME / "end") for p in d.glob("*.json"))


def begin(what):
    if (now := training() or 0.0) > 24.7:
        print(f"training at {now:.1f} s an iteration: not started")
        sys.exit(1)
    for x in ("parts", "star", "map"):
        (HOME / x).mkdir(parents=True, exist_ok=True)
    R.SEEN["spent"] = spent()
    print(f"{what}: {R.SEEN['spent'] / 3600:.4f} core-hours before", flush=True)
    return time.time()


def done(start):
    print(f"{spent() / 3600:.4f} core-hours in all, {time.time() - start:.0f} s; training at {training() or 0:.1f} s", flush=True)


# ---------------------------------------------------------------- F*


def star(job):
    """t36_map.critical once, kept"""
    game, copy, name, infosets = job
    p = HOME / "star" / f"{SHORT[game]}-{name}-{copy}.json"
    if p.exists() and tuple(json.loads(p.read_text())["where"]) == tuple(infosets):
        return json.loads(p.read_text())
    G.idle()
    start = time.time()
    r = M.critical(game, RULE, copy, K.when(copy), infosets)
    r = {k: v if isinstance(v, (str, int)) else float(v) for k, v in r.items()} | dict(name=name, where=[int(i) for i in infosets], cpu=time.time() - start)
    F.keep(p, r)
    return r


def stars(todo):
    with ProcessPoolExecutor(min(JOBS, room(), len(todo))) as pool:
        return list(pool.map(star, todo))


def factors():
    start = begin("factors")
    d = pd.DataFrame(stars([(g, k, "ends4", ENDS4) for g in (F.PLAIN, F.LOSING) for k in range(1, 6)]))
    d.drop(columns="where").to_csv(R.RESULTS / "t36-kick2-factors.csv", index=False)
    print(d[["game", "copy", "infosets", "factor", "h", "grow", "star", "back", "star_product", "factor_inf", "h_inf", "at_10", "at_1000", "at_1e+06"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    done(start)
    return 0


# ---------------------------------------------------------------- the runs


def load(p):
    with np.load(p) as z:
        return dict(z)


def part(j):
    return HOME / "parts" / f"{SHORT[j[0]]}-{j[1]}-{j[2]}.npz"


def run(j):
    """j: game, version, copy, factor, infosets"""
    game, version, copy, f, where = j
    p = part(j)
    if p.exists() and K.value(p, "f") == f:
        return True
    if not R.clear(HOURS):
        return False
    out = K.made(G.nudge(K.base(game), copy), RULE, copy, f, where, 0, None, HOME / f"{p.stem}-{os.getpid()}")
    assert out is not None
    with open(p.with_suffix(".new"), "wb") as h:
        np.savez_compressed(h, **out)
    p.with_suffix(".new").replace(p)
    return True


def batch(todo):
    for g in {j[0] for j in todo}:
        K.base(g)
    with ThreadPoolExecutor(many := min(JOBS, room())) as pool:
        ok = list(pool.map(run, todo))
    print(f"{sum(ok)} of {len(ok)} runs, {many} at a time")
    return all(ok)


def twin(copy):
    return R.SIGNAL, "nothing", copy, 1.0, (int(K.base(R.SIGNAL).ids[0]),)


def twins():
    start = begin("twins")
    some = [twin(k) for k in map(int, os.environ.get("COPIES", "1 2 3 4 5").split())]
    ok = batch(some)
    rows = []
    for j in some:
        if part(j).exists():
            z, t = load(part(j)), F.wide(R.SIGNAL)[2]
            n = pd.DataFrame(dict(zip(("infoset", "action"), zip(*F.names(K.base(R.SIGNAL)))))).assign(sum=z["moves"][0][0], share=z["moves"][0][1], any=z["moves"][0][2])
            n = n.merge(t, on=["infoset", "action"], suffixes=("_moves", ""))
            assert len(n) == len(t)
            rows.append(n[n["any"] > 0].assign(copy=j[2], changing=lambda x: x["any"] >= LEAST))
            print(f"copy {j[2]}: processor {float(z['cpu']):.1f} s, clock {float(z['seconds']):.1f} s, raw {int(z['bytes']) / 1e6:.0f} MB, part {part(j).stat().st_size / 1e6:.1f} MB")
    d = pd.concat(rows)
    d.to_csv(R.RESULTS / "t36-kick2-lists.csv", index=False)
    c = d[d.changing]
    print(c.groupby(["copy", "cls"]).agg(actions=("infoset", "size"), infosets=("infoset", "nunique")).unstack(fill_value=0).to_string())
    print(c.groupby("copy").agg(actions=("infoset", "size"), infosets=("infoset", "nunique")).to_string())
    done(start)
    return 0 if ok else 1


# ---------------------------------------------------------------- signal's sets


def chosen(name):
    """{copy: infosets} of the list `needed` or `any`"""
    d = pd.read_csv(R.RESULTS / "t36-kick2-lists.csv")
    d = d[d.changing & ((name == "any") | (d.cls == "always played"))]
    return {int(k): tuple(sorted(set(x.infoset.tolist()))) for k, x in d.groupby("copy")}


def lists():
    """F* for the first list of every copy, and for the second where there is none"""
    start = begin("lists")
    first = stars([(R.SIGNAL, k, "needed", w) for k, w in chosen("needed").items()])
    rest = [int(r["copy"]) for r in first if math.isnan(r["star"])]
    second = stars([(R.SIGNAL, k, "any", chosen("any")[k]) for k in rest]) if rest else []
    d = pd.DataFrame([r | dict(infosets_n=len(r["where"])) for r in first + second])
    d.drop(columns="where").to_csv(R.RESULTS / "t36-kick2-stars.csv", index=False)
    print(d[["name", "copy", "infosets", "factor", "h", "grow", "star", "back", "star_product", "back_product", "factor_inf", "h_inf", "at_10", "at_100", "at_1000", "at_10000", "at_1e+06", "cpu"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    done(start)
    return 0


# ---------------------------------------------------------------- the map


def row(g, W, ids):
    """`all`'s row of t36_map.read, without the other sets"""
    W = M.longest(M.finish(g, W))
    if len(W.t) < M.SHORT:
        return dict(passes=len(W.t))
    on, still = zip(*M.kinds(g, W)[0]["all"])
    sigma, th = [M.played(s, z).mean(axis=0) for s, z in zip(g.side, W.z)], [v.mean(axis=0) for v in W.th]
    sums = [M.total(s, z * (o | q)) for s, z, o, q in zip(g.side, W.z, on, still)]
    m = M.Map(g, on, sigma, [(v > 0).all(axis=0) for v in sums], still).scale([np.median(v, axis=0) for v in sums])
    if not len(m.h):
        return dict(passes=len(W.t))
    r = dict(passes=len(W.t), seqs=sum(map(len, m.idx)), rank=len(m.h), h=m.h[0], h2=m.h[1] if len(m.h) > 1 else 0.0, edges=int((m.h > M.EDGE).sum()))
    r["factor"], r["angle"], v = m.largest(th, True)
    for lead, moves in (("", v), ("h_", m.moves((m.U[:, 0], m.V[:, 0])))):
        r |= {f"{lead}{a}{j + 1}": x for j, t in enumerate(M.names(g, ids, moves, m.inf)[0]) for a, x in zip(("top", "top_share"), t)}
    r["grow"], r["grow_own"] = m.product(W, sums=sums)[0], m.product(W, True, sums)[0]
    return r


def states(g, z):
    """A part's last 300 passes as t36_map.record returns them"""
    lens = np.zeros(max(int(s.ids.max()) for s in g.side) + 1, int)
    for s in g.side:
        lens[s.ids] = s.lens
    first, W = np.cumsum(lens) - lens, SimpleNamespace(t=z["state_t"], R=[], m=[], th=[])
    assert (np.diff(W.t) == 1).all() and len(W.t) == M.WIDTH and lens.sum() == z["state_regret"].shape[1] and len(lens) == z["state_scale"].shape[1]
    for s in g.side:
        col = np.concatenate([first[i] + np.arange(n) for i, n in zip(s.ids, s.lens)])
        W.m.append(np.c_[np.zeros(M.WIDTH), z["state_instant"][:, col]])
        W.R.append(np.c_[np.zeros(M.WIDTH), z["state_regret"][:, col]])
        W.th.append(z["state_scale"][:, s.ids])
    return W


def tree(game, copy):
    """(the copy, its tree for t36_map)"""
    raw, f = G.nudge(K.base(game), copy), M.HOME / f"kick2-{os.getpid()}-{copy}.tree"
    g = M.X.Tree(raw.save(f), M.HOME)
    f.unlink()
    return raw, g


def before(copy):
    """Signal's twin in the window that F* is read from, and the factor with a kick F (inf: they don't respond) at the second list alone and with infoset
    437 too, where the largest mode of copies 2, 4 and 5 is"""
    p = HOME / "map" / f"before-{copy}.json"
    old = json.loads(p.read_text()) if p.exists() else dict(rows=[{}], cpu=0.0)
    if "with437_inf" not in old["rows"][0]:
        G.idle()
        start, raw, f = time.time(), G.nudge(K.base(R.SIGNAL), copy), M.HOME / f"kick2-before-{os.getpid()}.tree"
        g = M.X.Tree(raw.save(f), M.HOME)
        W = M.record(g, f, RULE, K.when(copy) - M.WIDTH, M.WIDTH)
        f.unlink()
        r, V = row(g, W, raw.ids), M.longest(M.finish(g, W))
        for name, more in (("list", ()), ("with437", (437,))):
            here = [np.isin(raw.ids[a.ids], [*chosen("any")[copy], *more]) for a in g.side]
            for f_ in (10, 100, np.inf):
                r[f"{name}_{f_}"], r[f"{name}_h_{f_}"], _ = M.after(g, V, here, f_)
        F.keep(p, dict(rows=[{k: v if isinstance(v, str) else float(v) for k, v in r.items()} | dict(copy=copy)], cpu=old["cpu"] + time.time() - start))
    return json.loads(p.read_text())["rows"][0]


def controls(copy, where):
    """{version: infosets} for signal's copy"""
    t, d = F.wide(R.SIGNAL)[2], pd.read_csv(R.RESULTS / "t36-kick2-lists.csv")
    bad, by = set(d.infoset[(d["copy"] == copy) & d.changing]), t.groupby("infoset")
    player, may = by.player.first().to_dict(), [i for i in by.groups if i not in bad and by.met.all()[i] and by.on.sum()[i] >= 2]
    raw, f = G.nudge(K.base(R.SIGNAL), copy), M.HOME / f"kick2-reach-{os.getpid()}.tree"
    g = M.X.Tree(raw.save(f), M.HOME)
    W = M.longest(M.finish(g, M.record(g, f, RULE, K.when(copy) - M.WIDTH, M.WIDTH)))
    f.unlink()
    plans, reach = [], {}
    for a, z in zip(g.side, W.z):
        q = a.behaviour(M.played(a, z).mean(axis=0), np.zeros(a.n))
        q[0] = 1.0
        plans.append(a.plan(q))
    for p, a in enumerate(g.side):
        reach |= {int(raw.ids[i]): math.log10(max(x, 1e-300)) for i, x in zip(a.ids, g.reach(p, plans[1 - p]) * plans[p][a.parent])}
    out, near = {}, []
    for p in (1, 2):
        a, b = [i for i in where if player[i] == p], [i for i in may if player[i] == p]
        assert len(b) >= len(a), f"too few infosets of player {p} left: {len(b)} for {len(a)}"
        near += [(i, b[j]) for i, j in zip(a, M.linear_sum_assignment(np.abs(np.array([reach[i] for i in a])[:, None] - np.array([reach[i] for i in b])))[1])]
        print(f"copy {copy}, player {p}: {len(a)} of {len(b)}")
    print("matched (reach, log10):", ", ".join(f"{i} {reach[i]:.1f}: {k} {reach[k]:.1f}" for i, k in near))
    out["c1"] = tuple(sorted(k for _, k in near))
    for n in (1, 2):
        rng = np.random.default_rng(n)
        out[f"c{n + 1}"] = tuple(sorted(int(i) for p in (1, 2) if (many := sum(player[i] == p for i in where)) for i in rng.choice([i for i in may if player[i] == p], many, replace=False)))
    return out


def sets():
    """The kicked runs there are"""
    d, rows = pd.read_csv(R.RESULTS / "t36-kick2-stars.csv"), []
    for x in d[d.star.notna()].drop_duplicates("copy").itertuples():
        where = tuple(map(int, x.infosets.split()))
        for v, w in ({"strong": where} | controls(x.copy, where)).items():
            rows.append(dict(game=x.game, version=v, copy=x.copy, list=x.name, star=x.star, factor=3 * x.star, infosets=" ".join(map(str, w)), shared=len(set(w) & set(where))))
    d = pd.read_csv(R.RESULTS / "t36-kick2-factors.csv")
    assert d.star.isna().all()                                               # else P12's runs belong here too
    d = pd.DataFrame(rows)
    d.to_csv(R.RESULTS / "t36-kick2-sets.csv", index=False)
    print(d.to_string(index=False))
    return 0


def prior():
    start = begin("before")
    with ProcessPoolExecutor(min(JOBS, room())) as pool:
        d = pd.DataFrame(pool.map(before, range(1, 6)))
    d.to_csv(R.RESULTS / "t36-kick2-before.csv", index=False)
    print(d.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    done(start)
    return 0


# ---------------------------------------------------------------- the kicked runs


def planned():
    d = pd.read_csv(R.RESULTS / "t36-kick2-sets.csv")
    return [(x.game, x.version, int(x.copy), x.factor, tuple(map(int, x.infosets.split()))) for x in d.itertuples()]


def changes(z, slots):
    """Per window the share of its iterations in which one of these slots changes: sum or share, sum, share"""
    m, out = z["moves"].shape[2], []
    for x in z["flips"]:
        s, u = np.unpackbits(x)[:2 * K.WIDTH * m].reshape(2, K.WIDTH, m).astype(bool)[:, :, slots]
        out.append([(s | u).any(1).mean(), s.any(1).mean(), u.any(1).mean()])
    return np.array(out)


def runs():
    start, todo = begin("runs"), planned()
    ok, copies = batch(todo), sorted({j[2] for j in todo})
    names = F.names(K.base(R.SIGNAL))
    d, l, rows, w, m, curve = pd.read_csv(R.RESULTS / "t36-kick2-sets.csv"), pd.read_csv(R.RESULTS / "t36-kick2-lists.csv"), [], [], [], []
    for j in [twin(k) for k in range(1, 6)] + todo:
        if not part(j).exists():
            continue
        z, at = load(part(j)), K.when(j[2])
        key, end = dict(rule=RULE, game=j[0], version=j[1], copy=j[2]), at + K.AFTER
        at_ = set(d[(d["copy"] == j[2]) & (d.version == "strong")].infosets.map(str.split).explode().astype(int)) if j[2] in copies else set(chosen("any")[j[2]])
        c = l[(l["copy"] == j[2]) & l.changing]
        listed = {(i, a) for i, a in zip(c.infoset, c.action) if i in at_}
        look, every = [q for q, x in enumerate(names) if x in listed], [q for q, x in enumerate(names) if x[0] in at_]
        a, b = changes(z, look), changes(z, every)
        w += [key | dict(end=e, any=x[0], sum=x[1], share=x[2], all_any=y[0], all_sum=y[1], all_share=y[2]) for e, x, y in zip(K.ENDS, a, b)]
        m += [key | dict(end=e, infoset=names[q][0], action=names[q][1], sum=int(y[0, q]), share=int(y[1, q]), any=int(y[2, q]), watched=q in look, kicked=j[1] != "nothing" and names[q][0] in j[4]) for e, y in zip(K.ENDS, z["moves"]) for q in np.flatnonzero(y[2])]
        rows.append(key | dict(at=at, factor=float(z["f"]), kicked=len(j[4]) if j[1] != "nothing" else 0, before=K.error(z, at - K.WIDTH, at - 50), after=K.error(z, end - K.WIDTH + 50, end), before_all=K.error(z, at - K.WIDTH, at - 1, None),
                               after_all=K.error(z, end - K.WIDTH + 1, end, None), best=float(np.minimum(z["nc"], z["last"]).min()), cpu=float(z["cpu"])))
        curve.append(pd.DataFrame(key | dict(after=z["steps"] - at, last=z["last"], nc=z["nc"])))
    d = pd.DataFrame(rows)
    t = d[d.version == "nothing"].set_index("copy")
    for name in ("after", "after_all"):
        d[f"twin_{name}"] = d["copy"].map(t[name])
    d["fell"], d["below_twin"] = d.before / d.after, d.twin_after / d.after
    for name, x in (("", d), ("-windows", pd.DataFrame(w)), ("-moves", pd.DataFrame(m))):
        x.to_csv(R.RESULTS / f"t36-kick2{name}.csv", index=False)
    pd.concat(curve).to_csv(R.RESULTS / "t36-kick2-curve.csv.gz", index=False)
    done(start)
    return table() or (0 if ok else 1)


def table():
    pd.set_option("display.width", 250)
    d, w, m = (pd.read_csv(R.RESULTS / f"t36-kick2{x}.csv") for x in ("", "-windows", "-moves"))
    key = ["version", "copy"]
    for name, x in (("", "any"), ("all_", "all_any")):
        by = w.set_index(key)
        d = d.merge(by[by.end >= 5000].groupby(key)[x].max().rename(f"{name}most"), on=key).merge(by[by.end == 1000][x].rename(f"{name}first"), on=key).merge(by[by.end == 0][x].rename(f"{name}prior"), on=key)
    d["quiet"], d["ratio"], d["fell"], d["under"] = d.most < 0.01, d.fell, d.fell >= 10, d.below_twin >= 10
    print(d[["version", "copy", "factor", "kicked", "quiet", "fell", "under", "before", "after", "twin_after", "ratio", "below_twin", "before_all", "after_all", "best", "prior", "first", "most", "all_prior", "all_most"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    for (v, k), x in m[(m.end >= 5000) & (m["copy"].isin(d["copy"][d.version == "strong"]))].groupby(["version", "copy"], sort=False):
        n = x.groupby(["infoset", "action", "watched"])["any"].sum() / (5 * (len(K.ENDS) - 2))
        print(f"{v}, copy {k}: {len(n)} actions change from 5,000 on; the mean number of changes in a window, * not watched:", "; ".join(f"{i}{a}{'' if o else '*'} {q:.3g}" for (i, a, o), q in n.sort_values(ascending=False)[:25].items()))
    return 0


# ---------------------------------------------------------------- the map after the kick


def mapped(job):
    """All runs of one game and copy"""
    game, copy = job
    p = HOME / "map" / f"after-{SHORT[game]}-{copy}.json"
    G.idle()
    old = [((r, g, v, k), K.part((r, g, v, k))) for r, g, v, k in K.jobs() if (g, k) == (game, copy)]
    new = [((RULE, game, v, copy), part((game, v, copy))) for v in VERSIONS if part((game, v, copy)).exists()]
    if not p.exists() or len(json.loads(p.read_text())["rows"]) != len(old + new):
        start, (raw, g), rows = time.process_time(), tree(game, copy), []
        for (r, _, v, k), f in old + new:
            z = load(f)
            assert float(z["range"]) == raw.range
            rows.append(dict(rule=r, game=game, version=v, copy=k) | {a: b if isinstance(b, str) else float(b) for a, b in row(g, states(g, z), raw.ids).items()})
        F.keep(p, dict(rows=rows, cpu=time.process_time() - start))
    return json.loads(p.read_text())["rows"]


def maps():
    start = begin("map")
    with ProcessPoolExecutor(min(JOBS, room())) as pool:
        d = pd.DataFrame([r for x in pool.map(mapped, [(g, k) for g in SHORT for k in range(1, 6)]) for r in x])
    d.to_csv(R.RESULTS / "t36-kick2-map.csv", index=False)
    done(start)
    return map_table()


def map_table():
    pd.set_option("display.width", 250)
    d = pd.read_csv(R.RESULTS / "t36-kick2-map.csv")
    d["grows"], d["grows_along"] = d.factor > 1 + M.TOL, d.grow_own > 1 + M.TOL
    d["version"] = pd.Categorical(d.version, ["nothing", "weak", "strong", "c1", "c2", "c3", "c4", "c5"])
    by = d.groupby(["rule", "game", "version"], observed=True)
    t = by[["factor", "h", "h2", "edges", "angle", "grow", "grow_own"]].median().join(by[["grows", "grows_along"]].sum()).join(by.size().rename("runs"))
    t["factors"], t["along - 1"] = by.factor.agg(lambda x: f"{x.min():.6g} to {x.max():.6g}"), by.grow_own.agg(lambda x: f"{x.min() - 1:.2g} to {x.max() - 1:.2g}")
    for lead in ("", "h_"):
        def tops(x):
            s = pd.concat([x.set_index(f"{lead}top{j}")[f"{lead}top_share{j}"] for j in (1, 2, 3)]).dropna()
            return " ".join(f"{i[1]}:{i[3:]} {v:.2f}" for i, v in (s.groupby(level=0).sum() / len(x)).sort_values(ascending=False)[:4].items())
        t[f"{lead}tops"] = by[list(d.columns)].apply(tops)
    print(t.to_string(float_format=lambda v: f"{v:.5g}"))
    return 0


def check():
    lines, base = [], K.base(R.SIGNAL)

    def say(ok, text):
        lines.append(("ok    " if ok else "WRONG ") + text)
        print(lines[-1], flush=True)
    ids, slots = [int(i) for i in base.ids], np.array([i for i, _ in F.names(base)])
    for j in planned():
        a, b, at = load(part(twin(j[2]))), load(part(j)), np.isin(slots, j[4])
        say(str(a["digest"]) == str(b["digest"]) and (a["before"] == b["before"]).all() and [ids[i] for i in b["where"]] == list(j[4]), f"{j[1]}, copy {j[2]}: the {int(a['before'][0]):,} recorded passes before the kick are the twin's bit for bit; the kick is at the {len(j[4])} infosets of the file")
        say((b["now_regret"][at] == a["now_regret"][at] * j[3]).all() and (b["now_regret"][~at] == a["now_regret"][~at]).all() and (a["now_regret"][at] > 0).any() and (b["now_instant"] == a["now_instant"]).all(),
            f"    right after it {int((a['now_regret'][at] > 0).sum())} positive sums there are {j[3]:.6g} times the twin's, all other {int((~at).sum())} are equal, and so are the pass's regrets")
    z, raw, d = load(part(twin(1))), G.nudge(base, 1), HOME / "check"
    d.mkdir(exist_ok=True)
    f, grid = raw.save(d / "game.tree"), [n for n in F.AT if n <= K.when(1) + K.AFTER]
    F.lab("run", "--jobs", 1, "--games", f"file:{f}", "--algos", RULE, "--est", "full", "--steps", grid[-1], "--at", ",".join(map(str, grid)), "--out", d / "c.csv")
    old = pd.read_csv(d / "c.csv", comment="#").set_index("steps")
    new = pd.DataFrame(dict(steps=z["steps"], nc=z["nc"], end=z["last"])).drop_duplicates("steps").set_index("steps")
    both = old.join(new, how="inner")
    say(len(both) > 40 and (both.nash_conv / raw.range == both.nc).all() and (both.nash_conv_last / raw.range == both.end).all(), f"twin of copy 1 beside `lab run`: {len(both)} shared readings from {both.index.min():,} to {both.index.max():,}, all equal in every bit")
    n = K.when(1)
    up, sigma, _ = F.cycle(f, RULE, n, K.WIDTH + 1, d)
    F.empty(d)
    on = sigma > 0                                                         # the strategies of the next iteration
    sums, shares = (up[1:] != up[:-1]).sum(0), (on[1:-1] != on[:-2]).sum(0)
    say((sums == z["moves"][0][0]).all() and np.abs(shares - z["moves"][0][1]).max() <= 1, f"the 1,000 iterations before its kick beside `lab cycle`: the changes of all {len(sums)} sums are the same ({sums.sum():,} in all), those of the shares to within {np.abs(shares - z['moves'][0][1]).max()} (one iteration fewer is compared)")
    for j in [twin(k) for k in range(1, 6)] + planned():
        z = load(part(j))
        m = z["moves"].shape[2]
        x = np.array([np.unpackbits(y)[:2 * K.WIDTH * m].reshape(2, K.WIDTH, m) for y in z["flips"]])
        if not ((x.sum(2) == z["moves"][:, :2]).all() and ((x[:, 0] | x[:, 1]).sum(1) == z["moves"][:, 2]).all()):
            say(False, f"{j[:3]}: the kept changes don't add up to the counts")
    say(True, "the kept changes add up to the counts in all nine runs (else a line above says so)")
    lens = np.array([len(x) for x in raw.acts])
    first = np.cumsum(lens) - lens
    for j in [twin(3)] + planned()[:1]:
        z, (raw, g) = load(part(j)), tree(R.SIGNAL, 3)
        plans = [a.plan(np.r_[1.0, z["end_last"][np.repeat(first[a.ids] - a.start, a.lens) + np.arange(1, a.n)]]) for a in g.side]
        mine = g.nash_conv(plans) * g.range / raw.range
        say(abs(mine - z["last"][-1]) < 1e-15 + 1e-6 * mine, f"{j[1]}, copy 3: the last strategies' NashConv by t36_traits' best replies {mine:.6e}, the binary's {z['last'][-1]:.6e}")
    (R.RESULTS / "t36-kick2-check.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return int(any(x.startswith("WRONG") for x in lines))


if __name__ == "__main__":
    G.idle()
    stages = dict(factors=factors, twins=twins, lists=lists, before=prior, sets=sets, runs=runs, map=maps, table=lambda: table() or map_table(), check=check)
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    sys.exit(stages[sys.argv[1]]())
