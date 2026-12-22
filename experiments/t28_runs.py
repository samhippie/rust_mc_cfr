"""Topic 28: which decisions make the learned e2v2 policies exploitable

    python experiments/t28_runs.py p1        P1's gain from seeing the hidden set, against every strategy's P2 (e10, e8)
    python experiments/t28_runs.py mixing    how often each strategy is near-certain or mixes strongly
    python experiments/t28_runs.py groups    class replacements, both together, the reverse, and the random controls
    python experiments/t28_runs.py swaps     the swap test at every infoset, F:/.../t28/swaps, and its summaries
    python experiments/t28_runs.py curves    P4's curves, P5's sets and the kinds of infosets, from the swap files
    python experiments/t28_runs.py confirm   the sets behind P4 and P5 swapped whole, and the largest faults together
    python experiments/t28_runs.py hiding    P2's first decision and its later play apart (e10); every first decision
    python experiments/t28_runs.py top       the worst infosets in game terms

Needs experiments/t28_data.py `build` and `sigmas`, and t28_reference.py `solve`. All offline on sequence forms
(experiments/swap_test.py). Definitions: topic 28's file, "Details fixed before the runs". Payoffs are in [-1, 1] and
every number is in payoff units unless a column's name ends in _range.

Classes, per infoset with two or more actions, from the reference's own rows (`classes`):
  off      the reference's own player reaches it with probability under 1e-3
  certain  on, and the reference's top action has at least 0.99
  mix      on, and its second action has at least 0.25
  between  on, neither
The sets `certain-any` and `mix-any` go by the completed reference's row alone, `off` infosets included.
A policy's number is the mean over the four endgames (e2v2 deals each with weight 1).

Random controls (`draw`): infosets with a choice in random order, each taken if it brings the total reach nearer to the
replaced set's. `depth`: matched apart per (endgame, seat, number of own earlier choices), reach under the learned
policy's self-play (the primary one). `total`: matched per endgame only. `br`: as `depth`, with reach against the best
response.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import swap_test as ST  # noqa: E402
import t28_data as D  # noqa: E402
import t28_reference as R  # noqa: E402

DRAWS = {"depth": 100, "total": 50, "br": 50}
CLASSES = ["certain", "mix", "between", "off"]
SETS = {"certain": ["certain"], "mix": ["mix"], "both": ["certain", "mix"], "between": ["between"], "off": ["off"],
        "certain+off": ["certain", "off"], "on": ["certain", "mix", "between"], "all": CLASSES}
NEAR = 1e-3  # P5: a second action worth within this of the best, payoff units per visit


def choice_depth(S):
    """Per infoset, how many of its player's earlier infosets on the way there had a choice"""
    out = np.zeros(S.NI, dtype=np.int64)
    for p in (0, 1):
        for I, slots, starts, which in S.layers[p]:
            up = S.parent[I]
            has = up < S.ns
            J = S.seq_inf[up[has]]
            out[I[has]] = out[J] + S.real[J]
    return out


def classes(S, ref, own_ref):
    """The class of every infoset (index into CLASSES; -1 without a choice)"""
    top = np.maximum.reduceat(ref, S.off[:-1])
    order = np.lexsort((-ref, S.seq_inf[:-2]))
    second = np.zeros(S.NI)
    second[S.real] = ref[order][S.off[:-1][S.real] + 1]
    c = np.where(top >= 0.99, 0, np.where(second >= 0.25, 1, 2))
    c = np.where(own_ref < R.OFF, 3, c)
    return np.where(S.real, c, -1), top, second


def reference(S, g, label):
    if label == "tremble":
        ref = np.load(D.DATA / "sigma" / f"{g}-tremble.npy")
        return ref, S.own_reach(S.plan(ref))
    return R.completed(S, g, label)


def members(cls, name, top=None, second=None):
    if name == "certain-any":  # by the completed reference's row alone, wherever it is
        return (cls >= 0) & (top >= 0.99)
    if name == "mix-any":
        return (cls >= 0) & (second >= 0.25)
    return np.isin(cls, [CLASSES.index(c) for c in SETS[name]])


# ---------------------------------------------------------------- P1


def private(S, o):
    """Player o's own first infoset above each of its infosets: its private set (a player sees its own team)"""
    out = np.arange(S.NI)
    for I, slots, starts, which in S.layers[o][1:]:
        out[I] = out[S.seq_inf[S.parent[I]]]
    return out


def shown(S, p, x):
    """p's best response when it sees the opponent's private set from the start: per set, the value; and the plain one"""
    o = 1 - p
    lab = np.append(private(S, o)[S.seq_inf[:-2]], [-1, -1])
    worlds = np.unique(lab[:-2][S.seq_player[:-2] == o])
    # the empty sequence of the opponent must carry no payoff, so that every terminal belongs to a world
    assert abs(S.mass[p][:, S.ns + o]).sum() == 0
    plain, u, v = S.best_response(p, x)
    y = S.plan(S.br_strategy(p, u, np.zeros(S.ns)))
    out = []
    for w in worlds:
        xw = np.where((lab == w) & (S.seq_player == o), x, 0.0)
        val, uw, _ = S.best_response(p, xw)
        weight = S.cf_reach(p, S.plan(S.uniform()) * ((lab == w) | (S.seq_player == p)))
        held = float(np.where(S.seq_player == p, y, 0.0) @ (S.pay[p] @ xw))
        out.append((w, weight[S.layers[p][0][0]].sum(), val, held, uw))
    return plain, u, out


def later(S, p, x, cd):
    """What seeing the opponent's private set is worth from p's (d+1)th choice on, for d = 0, 1, 2 (topic 12's G at D = d);
    and, per infoset of p, the chance and opponent reach of each set (the belief there, unnormalised)"""
    o = 1 - p
    lab = np.append(private(S, o)[S.seq_inf[:-2]], [-1, -1])
    worlds = np.unique(lab[:-2][S.seq_player[:-2] == o])
    plain = S.best_response(p, x)[0]
    parts = [np.where((lab == w) & (S.seq_player == o), x, 0.0) for w in worlds]
    gains = []
    for d in range(3):
        # p's infosets with at least d choices behind them are split by set, the others are not
        us = [S.pay[p] @ xw for xw in parts]
        for shown_now in (True, False):
            if not shown_now:
                us = [sum(us)]
            for u in us:
                for I, slots, starts, which in reversed(S.layers[p]):
                    keep = (cd[I] >= d) == shown_now
                    m = np.where(keep, np.maximum.reduceat(u[slots], starts), 0.0)
                    u += np.bincount(S.parent[I], m, minlength=S.ns + 2)
        gains.append(us[0][S.ns + p] - plain)
    return gains, np.array([S.cf_reach(p, xw) for xw in parts])


def p1():
    rows, roots, beliefs = [], [], []
    for g in ("e10", "e8"):
        S = D.seq(g)
        cd = choice_depth(S)
        labels = list(D.POLICIES) + [k for k, games in D.REFS.items() if g in games]
        for label in labels:
            s = D.sigma(g, label)
            x = S.plan(s)
            nc, value = S.nash_conv(s), S.value(s)
            for p in (0, 1):
                plain, u, ws = shown(S, p, x)
                total = sum(w[2] for w in ws)
                gains, reach = later(S, p, x, cd)
                own = S.own_reach(x)
                tot = reach.sum(axis=0)
                post = reach / np.where(tot > 0, tot, 1.0)
                ent = -(post * np.log(np.where(post > 0, post, 1.0))).sum(axis=0)
                for d in range(3):
                    m = (S.player == p) & S.real & (cd == d)
                    w = (own * tot)[m]
                    beliefs.append({"game": g, "label": label, "player": p + 1, "choice_depth": d, "G_from_here_range": gains[d] / S.range, "reach": w.sum(),
                                    "worlds": (w * np.exp(ent[m])).sum() / w.sum(), "likeliest_set": (w * post.max(axis=0)[m]).sum() / w.sum(),
                                    "reach_set_known": w[post.max(axis=0)[m] >= 0.95].sum() / w.sum()})
                rows.append({"game": g, "label": label, "player": p + 1, "sets": len(ws), "honest_br": plain, "seeing_br": total, "G": total - plain,
                             "G_range": (total - plain) / S.range, "nash_conv": nc, "value": value if p == 0 else -value})
                if g == "e10" and p == 0:
                    I = int(S.layers[0][0][0][0])
                    sl = np.arange(S.off[I], S.off[I + 1])
                    for k, (w, weight, val, held, uw) in enumerate(ws):
                        for a, j in enumerate(sl):
                            roots.append({"label": label, "set": k, "p": weight, "action": a, "sigma_p1": s[j], "value_seeing": uw[j] / weight,
                                          "value_honest_set": held / weight, "honest_root": int(np.argmax(u[sl])), "G_term_range": (val - held) / S.range})
                if g == "e10" and p == 1:
                    for k, I in enumerate(S.layers[1][0][0]):  # P2's first decision, one infoset per set
                        for a, j in enumerate(range(S.off[I], S.off[I + 1])):
                            roots.append({"label": label, "set": k, "p": np.nan, "action": 10 + a, "sigma_p1": s[j]})
    D.write(pd.DataFrame(rows), "t28-g")
    D.write(pd.DataFrame(roots), "t28-g-root")
    D.write(pd.DataFrame(beliefs), "t28-beliefs")
    print(pd.DataFrame(rows).to_string())


def mixing():
    """How each strategy mixes, weighted by its own self-play reach over infosets with a choice (the ML session's
    numbers in the topic's text: near-certain 56 / 19 / 60%, strong mixing 20 / 19 / 8%)"""
    rows = []
    for g in D.GAMES:
        S = D.seq(g)
        for label in list(D.POLICIES) + [k for k, games in D.REFS.items() if g in games]:
            s = D.sigma(g, label)
            sp, _, _ = S.reaches(s)
            _, top, second = classes(S, s, np.ones(S.NI))
            w = sp * S.real
            rows.append({"game": g, "label": label, "reach": w.sum(), "top_0.99": w[top >= 0.99].sum() / w.sum(), "second_0.25": w[second >= 0.25].sum() / w.sum(),
                         "second_0.1": w[second >= 0.1].sum() / w.sum()})
    D.write(pd.DataFrame(rows), "t28-mixing")
    print(pd.DataFrame(rows).to_string())


# ---------------------------------------------------------------- groups


def draw(rng, pools, reach, targets):
    """A random set with each pool's total reach near its target"""
    out = []
    for pool, target in zip(pools, targets):
        if target <= 0:
            continue
        order = rng.permutation(pool)
        r = reach[order]
        # greedy in random order: take an infoset if it brings the total nearer to the target. A vectorised first pass
        # takes the longest prefix under the target, the loop only runs over what may still fit
        c = np.cumsum(r)
        k = int(np.searchsorted(c, target, side="right"))
        out.append(order[:k])
        total = c[k - 1] if k else 0.0
        rest, rr = order[k:], r[k:]
        while True:
            gap = target - total
            fit = np.flatnonzero(rr < 2 * gap)
            if gap <= 0 or not len(fit) or gap < 1e-4 * target:
                break
            j = fit[0]
            out.append(rest[j:j + 1])
            total += rr[j]
            rest, rr = rest[j + 1:], rr[j + 1:]
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def groups_one(args):
    g, ref_label, controls = args
    S = D.seq(g)
    ref, own_ref = reference(S, g, ref_label)
    cls, top, second = classes(S, ref, own_ref)
    cd = choice_depth(S)
    nc_ref = S.nash_conv(ref)
    fixed = classes(S, *reference(S, g, "t12"))
    rows, draws = [], []
    for pol in D.POLICIES:
        s = D.sigma(g, pol)
        sp, br, own = S.reaches(s)
        nc = S.nash_conv(s)
        for name in list(SETS) + ["certain-any", "mix-any"]:
            m = members(cls, name, top, second)
            swapped = S.swapped(s, ref, m)
            rows.append({"game": g, "ref": ref_label, "policy": pol, "set": name, "infosets": int(m.sum()), "reach_self": sp[m].sum(), "reach_br": br[m].sum(),
                         "reach_self_all": sp[S.real].sum(), "reach_br_all": br[S.real].sum(), "nc_policy": nc, "nc_ref": nc_ref,
                         "nc_replaced": S.nash_conv(swapped), "nc_reverse": S.nash_conv(S.swapped(ref, s, m)),
                         "nc_replaced_t12_sets": S.nash_conv(S.swapped(s, ref, members(fixed[0], name, *fixed[1:])))})
            if not controls or name not in ("certain", "mix", "both"):
                continue
            for how, n in DRAWS.items():
                reach = br if how == "br" else sp
                key = np.zeros(S.NI, dtype=np.int64) if how == "total" else S.player * 100 + cd
                strata = np.unique(key[S.real])
                pools = [np.flatnonzero(S.real & (key == k)) for k in strata]
                targets = [reach[m & (key == k)].sum() for k in strata]
                rng = np.random.default_rng(zlib.crc32(f"{g} {pol} {name} {how}".encode()))
                for t in range(n):
                    pick = draw(rng, pools, reach, targets)
                    mask = np.zeros(S.NI, dtype=bool)
                    mask[pick] = True
                    draws.append({"game": g, "policy": pol, "set": name, "control": how, "draw": t, "infosets": len(pick), "reach": reach[pick].sum(),
                                  "reach_wanted": reach[m].sum(), "overlap_reach": reach[pick][m[pick]].sum(), "nc_replaced": S.nash_conv(S.swapped(s, ref, mask))})
    return rows, draws


def groups(jobs=3):
    tasks = [(g, "t12", True) for g in ("e8", "e9", "e10", "e7")]
    tasks += [(g, r, False) for r, gs in D.REFS.items() for g in gs if r != "t12"] + [(g, "tremble", False) for g in D.GAMES]
    t0 = time.time()
    rows, draws = [], []
    with Pool(jobs, initializer=ST.lower_priority) as pool:
        for a, b in pool.imap(groups_one, tasks, chunksize=1):
            rows += a
            draws += b
            print(f"  {a[0]['game']} {a[0]['ref']} done, {time.time() - t0:.0f}s", flush=True)
    D.write(pd.DataFrame(rows), "t28-groups")
    D.write(pd.DataFrame(draws), "t28-controls")


# ---------------------------------------------------------------- the swap test everywhere


def second_gap(S, i, ref):
    """Per infoset of player i, how much less the second-best action is worth than the best, per visit, against the
    reference opponent with the reference played below; nan where that opponent (with chance) never goes (under 1e-6)"""
    x = S.plan(ref)
    q, _ = S.action_values(i, x, ref)
    cf = S.cf_reach(i, x)
    q = q[:S.ns]
    order = np.lexsort((-q, S.seq_inf[:-2]))
    st = S.off[:-1]
    gap = np.full(S.NI, np.nan)
    ok = S.real & (S.player == i) & (cf >= 1e-6)
    gap[ok] = (q[order][st[ok]] - q[order][st[ok] + 1]) / cf[ok]
    return gap


def swap_columns(S, g, pol_sigma, ref_label):
    ref, own_ref = reference(S, g, ref_label)
    cls, top, second = classes(S, ref, own_ref)
    d = pd.DataFrame(S.table(pol_sigma, ref))
    I = d.infoset.to_numpy()
    best = np.zeros(S.ns, dtype=bool)
    order = np.lexsort((-ref, S.seq_inf[:-2]))
    best[order[S.off[:-1]]] = True
    d["choice_depth"] = choice_depth(S)[I]
    d["cls"] = np.array(CLASSES)[cls[I]]
    d["ref_top"], d["ref_second"] = top[I], second[I]
    d["own_ref"] = own_ref[I]
    d["gap"] = np.where(S.player == 0, second_gap(S, 0, ref), second_gap(S, 1, ref))[I]
    d["stray"] = 1 - np.add.reduceat(np.where(best, pol_sigma, 0.0), S.off[:-1])[I]  # probability off the reference's top action
    d["l1"] = np.add.reduceat(np.abs(pol_sigma - ref), S.off[:-1])[I]
    return d


def blurred(S, ref, target, lam):
    """The reference mixed with lam at one rate everywhere, the rate chosen for NashConv `target`"""
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if S.nash_conv((1 - mid) * ref + mid * lam) < target else (lo, mid)
    return (1 - hi) * ref + hi * lam, hi


def swaps_one(args):
    g, pol, ref_label = args
    S = D.seq(g)
    t0 = time.time()
    if pol.startswith("blur:"):  # a null: the reference blurred towards uniform play, as exploitable as the policy
        ref, _ = reference(S, g, ref_label)
        s, rate = blurred(S, ref, S.nash_conv(D.sigma(g, pol[5:])), S.uniform())
    else:
        s, rate = D.sigma(g, pol), np.nan
    d = swap_columns(S, g, s, ref_label)
    out = D.DATA / "swaps"
    out.mkdir(parents=True, exist_ok=True)
    d.insert(0, "game", g)
    d.to_csv(out / f"{g}-{pol.replace(':', '-')}-{ref_label}.csv.gz", index=False, float_format="%.9g")
    f = d.fault
    # the exact values against brute force (one full best response per swap) at the 20 largest and 20 random infosets
    ref, _ = reference(S, g, ref_label)
    nc = S.nash_conv(s)
    rng = np.random.default_rng(zlib.crc32(f"{g} {pol} {ref_label}".encode()))
    worst = 0.0
    for j in np.concatenate([np.argsort(-f.to_numpy())[:20], rng.choice(len(d), 20, replace=False)]):
        m = np.zeros(S.NI, dtype=bool)
        m[int(d.infoset[j])] = True
        worst = max(worst, abs(S.group(s, ref, m) - f[j]))
    pos = f > 0
    return {"game": g, "policy": pol, "ref": ref_label, "blur_rate": rate, "nash_conv": nc, "infosets": len(d), "with_fault_1e-9": int((f > 1e-9).sum()),
            "fault_sum": f.sum(), "fault_positive": f[pos].sum(), "fault_negative": f[~pos].sum(), "bound_sum": d.bound.sum(), "bound_positive": d.bound[d.bound > 0].sum(),
            "bound_below_fault": (f - d.bound).max(), "brute_force_difference": worst, "seconds": time.time() - t0}


def swaps(jobs=3):
    tasks = [(g, p, "t12") for g in ("e8", "e9", "e10", "e7") for p in list(D.POLICIES) + [f"blur:{k}" for k in D.POLICIES]]
    tasks += [(g, p, r) for r, gs in list(D.REFS.items()) + [("tremble", D.GAMES)] for g in gs for p in D.POLICIES if r != "t12"]
    rows = []
    with Pool(jobs, initializer=ST.lower_priority) as pool:
        for r in pool.imap(swaps_one, tasks, chunksize=1):
            rows.append(r)
            print({k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    D.write(pd.DataFrame(rows), "t28-swaps-summary")


# ---------------------------------------------------------------- summaries of the swap files (P4, P5, kinds)


def concentration(d, reach):
    """Ranked by fault per unit of reach: the share of the positive and of the net fault in the worst infosets holding
    1, 2, 5, 10, 20 and 50% of the reach, the last infoset in part; and how many infosets that is"""
    e = d[d[reach] > 0].copy()
    e["rate"] = e.fault / e[reach]
    e = e.sort_values("rate", ascending=False, kind="stable")
    r, f = e[reach].to_numpy(), e.fault.to_numpy()
    c = np.cumsum(r) / r.sum()
    out = {"reach_total": r.sum(), "fault_positive": d.fault[d.fault > 0].sum(), "fault_net": d.fault.sum(), "fault_positive_off_reach": d.fault[(d[reach] <= 0) & (d.fault > 0)].sum()}
    for x in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5):
        k = int(np.searchsorted(c, x))
        part = (x - (c[k - 1] if k else 0.0)) / (r[k] / r.sum())
        got = f[:k].sum() + part * f[k]
        gotp = np.maximum(f[:k], 0).sum() + part * max(f[k], 0)
        out |= {f"share_{x:g}": gotp / out["fault_positive"], f"net_share_{x:g}": got / out["fault_net"], f"infosets_{x:g}": k + 1}
    return out


def curves():
    conc, p5, kinds, bounds = [], [], [], []
    files = {}
    for f in sorted((D.DATA / "swaps").glob("*.csv.gz")):
        g, rest = f.name[:-len(".csv.gz")].split("-", 1)
        pol, ref = rest.rsplit("-", 1)
        files.setdefault((pol, ref), {})[g] = f
    # each endgame under a second reference stands beside the others' t12 rows
    for (pol, ref), have in sorted(files.items()):
        parts = {g: pd.read_csv(have.get(g, files.get((pol, "t12"), {}).get(g))) for g in D.GAMES}
        d = pd.concat(parts.values(), ignore_index=True)
        for reach in ("reach_self", "reach_br"):
            for scope, e in [("all four", d)] + list(parts.items()):
                if scope in have or scope == "all four":
                    conc.append({"policy": pol, "ref": ref, "reach": reach, "scope": scope} | concentration(e, reach))
        if not pol.startswith("blur"):
            cert = d.cls == "certain"
            near = cert & (d.gap <= NEAR)
            sets = {"near-tie": near, "near-tie, 2e-3": cert & (d.gap <= 2 * NEAR), "near-tie, 1e-4": cert & (d.gap <= NEAR / 10), "certain, not near": cert & (d.gap > NEAR),
                    "certain, no value": cert & d.gap.isna(), "mix": d.cls == "mix", "between": d.cls == "between", "off": d.cls == "off", "all": d.cls.notna()}
            for scope in ["all four"] + D.GAMES:
                w = d.game == scope if scope != "all four" else d.cls.notna()
                pos, net = d.fault[w & (d.fault > 0)].sum(), d.fault[w].sum()
                for name, m in sets.items():
                    e = d[m & w]
                    p5.append({"policy": pol, "ref": ref, "scope": scope, "set": name, "infosets": len(e), "reach_self_share": e.reach_self.sum() / d.reach_self[w].sum(),
                               "reach_br_share": e.reach_br.sum() / d.reach_br[w].sum(), "fault_positive": e.fault[e.fault > 0].sum(), "fault_net": e.fault.sum(),
                               "fault_share": e.fault[e.fault > 0].sum() / pos, "fault_net_share": e.fault.sum() / net,
                               "stray": (e.stray * e.reach_self).sum() / max(e.reach_self.sum(), 1e-300), "l1": (e.l1 * e.reach_self).sum() / max(e.reach_self.sum(), 1e-300)})
            if ref == "t12":
                d["reach_bin"] = pd.cut(d.reach_br, [-1, 0, 1e-6, 1e-4, 1e-2, 0.1, 10], labels=["0", "0-1e-6", "1e-6-1e-4", "1e-4-0.01", "0.01-0.1", ">0.1"])
                for by in (["game", "player", "cls"], ["game", "choice_depth"], ["reach_bin"], ["cls", "choice_depth"]):
                    for k, e in d.groupby(by, observed=True):
                        kinds.append({"policy": pol, "by": "/".join(by), "key": "/".join(str(v) for v in (k if isinstance(k, tuple) else (k,))), "infosets": len(e),
                                      "reach_self": e.reach_self.sum(), "reach_br": e.reach_br.sum(), "fault_positive": e.fault[e.fault > 0].sum(), "fault_net": e.fault.sum(), "bound": e.bound.sum()})
        # how far the linear bound is from the exact fault
        big = d.sort_values("bound", ascending=False).head(1000)
        b = d[d.bound > 1e-9]
        bounds.append({"policy": pol, "ref": ref, "infosets_with_bound": len(b), "bound_sum": b.bound.sum(), "fault_there": b.fault.sum(), "median_ratio": (b.fault / b.bound).median(),
                       "q10_ratio": (b.fault / b.bound).quantile(0.1), "top1000_ratio_of_sums": big.fault.sum() / big.bound.sum(), "top20_overlap": len(set(d.nlargest(20, "bound").index) & set(d.nlargest(20, "fault").index))})
    D.write(pd.DataFrame(conc), "t28-concentration")
    D.write(pd.DataFrame(p5), "t28-near-ties")
    D.write(pd.DataFrame(kinds), "t28-kinds")
    D.write(pd.DataFrame(bounds), "t28-bounds")
    slim = pd.concat([pd.read_csv(files[(p, "t12")][g]).assign(policy=p) for p in D.POLICIES for g in D.GAMES])
    slim = slim[(slim.fault.abs() > 1e-7) | (slim.reach_br > 1e-3)]
    D.write(slim[["policy", "game", "infoset", "player", "choice_depth", "actions", "cls", "reach_self", "reach_br", "bound", "fault", "gap", "stray", "ref_top", "ref_second"]], "t28-faults", "%.6g")
    print(len(slim), "rows in t28-faults")


# ---------------------------------------------------------------- whole groups, picked from the single faults


def confirm():
    """Faults need not add up, so the sets behind P4 and P5 are swapped whole: the infosets holding the worst 10% of the
    reach (both reaches), the k largest single faults of the policy (all four endgames together), the near-ties, and,
    post hoc, the on infosets where the reference mixes at all (second action at least 0.1 or 0.2) and the on infosets
    the reference opponent never comes to (its reach there under 1e-6), the infosets the policy's own self-play rarely
    visits, the mix set split by whether the reference opponent comes there and by the policy's own second action, and
    each player's first decision. About three minutes"""
    rows, seconds = [], {}
    for g in D.GAMES:
        S = D.seq(g)
        for pol in D.POLICIES:
            s = D.sigma(g, pol)
            seconds[g, pol] = classes(S, s, np.ones(S.NI))[2]
    for ref_label in ("t12", "w6000", "plain"):
        picks = {}
        for pol in D.POLICIES:
            parts = []
            for g in D.GAMES:
                f = D.DATA / "swaps" / f"{g}-{pol}-{ref_label}.csv.gz"
                parts.append(pd.read_csv(f if f.exists() else D.DATA / "swaps" / f"{g}-{pol}-t12.csv.gz"))
            d = pd.concat(parts, ignore_index=True)
            d["own_second"] = np.concatenate([seconds[g, pol][x.infoset.to_numpy()] for g, x in zip(D.GAMES, parts)])
            for reach in ("reach_self", "reach_br"):
                e = d[d[reach] > 0]
                e = e.loc[(e.fault / e[reach]).sort_values(ascending=False, kind="stable").index]
                k = int(np.searchsorted(np.cumsum(e[reach]) / e[reach].sum(), 0.1)) + 1
                picks[pol, f"worst 10% of {reach}"] = e.head(k)
            for k in (1, 3, 10, 30, 100):
                picks[pol, f"top {k}"] = d.nlargest(k, "fault")
            on = d.cls != "off"
            picks[pol, "near-ties"] = d[(d.cls == "certain") & (d.gap <= NEAR)]
            picks[pol, "second >= 0.1"] = d[on & (d.ref_second >= 0.1)]
            picks[pol, "second >= 0.2"] = d[on & (d.ref_second >= 0.2)]
            picks[pol, "opponent never there"] = d[on & d.gap.isna()]
            mix, comes = d.cls == "mix", d.gap.notna()
            picks[pol, "mix, opponent comes"] = d[mix & comes]
            picks[pol, "mix, opponent never there"] = d[mix & ~comes]
            picks[pol, "mix, policy's second < 0.05"] = d[mix & (d.own_second < 0.05)]
            picks[pol, "mix, policy's second 0.05 to 0.25"] = d[mix & (d.own_second >= 0.05) & (d.own_second < 0.25)]
            picks[pol, "mix, policy's second >= 0.25"] = d[mix & (d.own_second >= 0.25)]
            picks[pol, "mix, policy's second >= 0.05"] = d[mix & (d.own_second >= 0.05)]
            picks[pol, "mix, opponent comes, policy's second >= 0.05"] = d[mix & comes & (d.own_second >= 0.05)]
            picks[pol, "certain, opponent comes"] = d[(d.cls == "certain") & comes]
            for cut in (1e-2, 1e-3, 1e-4):
                picks[pol, f"self-play reach < {cut:g}"] = d[d.reach_self < cut]
            for i in (1, 2):
                picks[pol, f"P{i}'s first decision"] = d[(d.choice_depth == 0) & (d.player == i)]
        for g in D.GAMES:
            S = D.seq(g)
            ref, _ = reference(S, g, ref_label if g in D.REFS[ref_label] else "t12")
            for (pol, name), e in picks.items():
                s = D.sigma(g, pol)
                m = np.zeros(S.NI, dtype=bool)
                e = e[e.game == g]
                m[e.infoset.to_numpy()] = True
                rows.append({"ref": ref_label, "policy": pol, "set": name, "game": g, "infosets": len(e), "reach_self": e.reach_self.sum(), "reach_br": e.reach_br.sum(),
                             "fault_sum": e.fault.sum(), "fault_positive": e.fault.clip(lower=0).sum(), "nc_policy": S.nash_conv(s), "nc_replaced": S.nash_conv(S.swapped(s, ref, m))})
    d = pd.DataFrame(rows)
    D.write(d, "t28-confirm")
    a = d.groupby(["ref", "set", "policy"], sort=False)[["infosets", "fault_sum", "nc_policy", "nc_replaced"]].sum()
    a["removed"] = 1 - a.nc_replaced / a.nc_policy
    print(a.unstack()[["removed", "infosets"]].to_string())


# ---------------------------------------------------------------- P2's hiding, taken apart, and first decisions


def hiding():
    """e10 (post hoc): the honest and the seeing best response of P1 against four P2s: the reference, the learned one,
    and each with the other's first decision (Zapdos's, one row per hidden set). `first`: what the opponent's best
    response makes of every first action, against the learned player and with that player's first decision replaced"""
    S = D.seq("e10")
    ref, _ = reference(S, "e10", "t12")
    first = np.zeros(S.NI, dtype=bool)
    first[S.layers[1][0][0]] = True
    ref_value = S.best_response(0, S.plan(ref))[0]
    rows = []
    for pol in D.POLICIES:
        s = D.sigma("e10", pol)
        for name, x in (("reference", ref), ("learned", s), ("learned, first decision from the reference", S.swapped(s, ref, first)),
                        ("reference, first decision from the learned", S.swapped(ref, s, first))):
            plain, _, ws = shown(S, 0, S.plan(x))
            total = sum(w[2] for w in ws)
            rows.append({"policy": pol, "P2": name, "honest_br": plain, "given_away": plain - ref_value, "seeing_br": total, "G_range": (total - plain) / S.range})
    D.write(pd.DataFrame(rows), "t28-hiding")
    print(pd.DataFrame(rows).to_string())
    rows = []
    for g in D.GAMES:
        N = Names(g)
        S = N.S
        ref, _ = reference(S, g, "t12")
        for pol in D.POLICIES:
            s = D.sigma(g, pol)
            for i in (0, 1):
                o = 1 - i
                m = np.zeros(S.NI, dtype=bool)
                m[S.layers[i][0][0]] = True
                res = [S.best_response(o, S.plan(x)) for x in (s, S.swapped(s, ref, m), ref)]
                tops = S.layers[o][0][0]
                weight = S.cf_reach(o, S.plan(s))
                for I in tops:
                    _, _, names = N.describe(int(I))
                    for a, j in zip(names, range(S.off[I], S.off[I + 1])):
                        rows.append({"game": g, "policy": pol, "learner": i + 1, "opponent_infoset": int(I), "action": a, "learned_row_of_opponent": s[j], "reference_row_of_opponent": ref[j],
                                     "br_value_vs_learned": res[0][1][j] / weight[I], "br_value_first_replaced": res[1][1][j] / weight[I], "br_value_vs_reference": res[2][1][j] / weight[I],
                                     "br_total_vs_learned": res[0][0], "br_total_first_replaced": res[1][0], "br_total_vs_reference": res[2][0]})
    D.write(pd.DataFrame(rows), "t28-first")
    d = pd.DataFrame(rows)
    print(d[(d.policy == "annealed") & d.game.isin(["e9", "e10"])].drop(columns=["policy"]).to_string())


# ---------------------------------------------------------------- the worst infosets in game terms

# each side's Pokemon (the active one first) and their moves in choice order (a set's moves sorted by move id, as
# pokesim's normalized_set does), from the presets' texts and the team pool; a list where the deal picks the set
MONS = {
    "e7": [[("Aerodactyl", ["Double-Edge", "Earthquake", "Rock Slide", "HP Flying"]),
            ("Lanturn", [["Surf", "Thunderbolt", "Rest", "Sleep Talk"], ["Surf", "Ice Beam", "Thunderbolt", "Toxic"]])],
           [("Dugtrio", ["Earthquake", "Rock Slide", "Sludge Bomb", "HP Bug"]), ("Tauros", ["Double-Edge", "Earthquake", "Return", "HP Ghost"])]],
    "e8": [[("Zapdos", ["Thunderbolt", "Toxic", "Protect", "HP Ice"]),
            ("Gengar", [["Ice Punch", "Thunderbolt", "Explosion", "Substitute"], ["Ice Punch", "Thunderbolt", "Explosion", "Will-O-Wisp"]])],
           [("Swampert", [["Hydro Pump", "Earthquake", "Toxic", "Protect"], ["Hydro Pump", "Earthquake", "Toxic", "Refresh"], ["Hydro Pump", "Ice Beam", "Earthquake", "Toxic"]]),
            ("Starmie", ["Surf", "Thunderbolt", "Psychic", "Recover"])]],
    "e9": [[("Houndoom", ["Fire Blast", "Pursuit", "Crunch", "Will-O-Wisp"]), ("Snorlax", ["Body Slam", "Earthquake", "Self-Destruct", "Curse"])],
           [("Gengar", ["Ice Punch", "Thunderbolt", "Destiny Bond", "Will-O-Wisp"]), ("Starmie", ["Surf", "Ice Beam", "Psychic", "Recover"])]],
    "e10": [[("Gyarados", ["Hydro Pump", "Earthquake", "HP Flying", "Dragon Dance"]), ("Jolteon", ["Thunderbolt", "Substitute", "Baton Pass", "HP Ice"])],
            [("Zapdos", ["Thunderbolt", "Substitute", "Baton Pass", "HP Ice"]),
             ("Swampert", [["Hydro Pump", "Earthquake", "Toxic", "Protect"], ["Hydro Pump", "Earthquake", "Toxic", "Refresh"], ["Hydro Pump", "Ice Beam", "Earthquake", "Toxic"]])]]}
# the deal's outcomes: (P1's set, P2's set) and the probability it must have
DEALS = {"e7": [((a, 0), p) for a, p in enumerate([11 / 21, 10 / 21])],
         "e8": [((a, b), p * q / 110) for a, p in enumerate([6, 4]) for b, q in enumerate([6, 3, 2])],
         "e9": [((0, 0), 1.0)], "e10": [((0, b), q / 11) for b, q in enumerate([6, 3, 2])]}


class Names:
    """Histories of a tree file in words"""

    def __init__(self, g):
        self.g = g
        path = D.TREES / f"{g}.tree"
        with open(path, "rb") as f:
            f.read(8)
            name_len, n, E, NI = (int(v) for v in np.frombuffer(f.read(32), dtype="<u8"))
        at = 40 + name_len
        self.nodes = np.memmap(path, dtype=ST.NODE, mode="r", offset=at, shape=(n,))
        self.child = np.memmap(path, dtype="<u4", mode="r", offset=at + 17 * n, shape=(E,))
        self.chance = np.memmap(path, dtype="<f8", mode="r", offset=at + 17 * n + 4 * E, shape=(E,))
        self.first = np.concatenate([[0], np.cumsum(self.nodes["edges"], dtype=np.int64)])
        self.S = D.seq(g)
        self.choice = np.load(D.DATA / "sigma" / f"{g}-legal.npy")
        if self.nodes["kind"][0] == 1:
            got = self.chance[:self.first[1]]
            assert np.allclose(got, [p for _, p in DEALS[g]]), f"{g}: the deal is {got}"

    def path(self, node):
        """(node, edge) pairs from the root to the node: the tree is in preorder"""
        out, at = [], 0
        while at != node:
            c = self.child[self.first[at]:self.first[at + 1]]
            k = int(np.searchsorted(c, node, side="right")) - 1
            out.append((at, k))
            at = int(c[k])
        return out

    def action(self, side, active, sets, choice):
        if choice >= 4:
            return f"switch to {MONS[self.g][side][choice - 4][0]}"
        name, moves = MONS[self.g][side][active[side]]
        return (moves[sets[side]] if isinstance(moves[0], list) else moves)[choice]

    def describe(self, infoset):
        """(the infoset's player and active Pokemon, what happened before, its actions' names), at its first history. The
        opponent's set is left out of the words: the player does not know it"""
        S, active, sets, words, turn = self.S, [0, 0], (0, 0), [], []
        for node, k in self.path(int(S.arrays["rep"][infoset])):
            kind = int(self.nodes["kind"][node])
            if kind == 1:
                if node == 0:
                    sets = DEALS[self.g][k][0]
                elif turn:
                    n = int(self.nodes["edges"][node])
                    words.append(" / ".join(turn) + (f" (outcome {k + 1} of {n}, chance {self.chance[self.first[node] + k]:.3f})" if n > 1 else ""))
                    turn = []
                continue
            I = int(self.nodes["infoset"][node])
            c = int(self.choice[S.off[I] + k])
            turn.append(f"P{kind - 1} {self.action(kind - 2, active, sets, c)}")
            if c >= 4:
                active[kind - 2] = c - 4
        p = int(S.player[infoset])
        who = MONS[self.g][p][active[p]][0]
        own = [f"{m[0]}'s set {'/'.join(m[1][sets[p]])}" for m in MONS[self.g][p] if isinstance(m[1][0], list)]
        names = [self.action(p, active, sets, int(self.choice[j])) for j in range(S.off[infoset], S.off[infoset + 1])]
        return f"P{p + 1} {who}" + (f" ({'; '.join(own)})" if own else ""), "; ".join(words) or "first decision", names


def top(n=12):
    """Per policy, the infosets with the largest exact faults (completed t12 as reference), with both rows in words"""
    rows = []
    for g in D.GAMES:
        N = Names(g)
        S = N.S
        ref, _ = reference(S, g, "t12")
        q = np.where(S.seq_player[:-2] == 0, S.action_values(0, S.plan(ref), ref)[0][:S.ns], S.action_values(1, S.plan(ref), ref)[0][:S.ns])
        cf = np.where(S.player == 0, S.cf_reach(0, S.plan(ref)), S.cf_reach(1, S.plan(ref)))
        for pol in D.POLICIES:
            s = D.sigma(g, pol)
            d = pd.read_csv(D.DATA / "swaps" / f"{g}-{pol}-t12.csv.gz").sort_values("fault", ascending=False).head(n)
            for rank, r in enumerate(d.itertuples(), 1):
                who, before, names = N.describe(int(r.infoset))
                sl = range(S.off[r.infoset], S.off[r.infoset + 1])
                rows.append({"game": g, "policy": pol, "rank": rank, "infoset": r.infoset, "who": who, "before": before, "cls": r.cls, "fault": r.fault, "bound": r.bound,
                             "reach_self": r.reach_self, "reach_br": r.reach_br, "gap": r.gap,
                             "rows": "; ".join(f"{a} {s[j]:.3f} vs {ref[j]:.3f} " + (f"(value {q[j] / cf[r.infoset]:+.4f})" if cf[r.infoset] >= 1e-6 else "(no value)") for a, j in zip(names, sl))})
    D.write(pd.DataFrame(rows), "t28-top")


if __name__ == "__main__":
    ST.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    jobs = [int(a) for a in sys.argv[2:3]]
    if what == "p1":
        p1()
    elif what == "mixing":
        mixing()
    elif what == "groups":
        groups(*jobs)
    elif what == "swaps":
        swaps(*jobs)
    elif what == "curves":
        curves()
    elif what == "confirm":
        confirm()
    elif what == "hiding":
        hiding()
    elif what == "top":
        top()
    else:
        raise SystemExit(__doc__)
