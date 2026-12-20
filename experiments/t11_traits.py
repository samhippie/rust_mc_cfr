"""Topic 11, P1: the tier-1 traits at plain CFR's 100-iteration average on all 276 corpus games

    python experiments/t11_traits.py [JOBS]       (default 6 processes)

Topic 01 measured its traits at `cfr100` on the 136 LP games only (it needed sigma* there).
Phase 6's predictor (analysis/predict.py) needs them on all 276 of E4's corpus, so this
recomputes them on every game with topic 08's flat-array tree (experiments/t08_noise.py
`Tree`, which scales to the 300,000-node games), at the same profile: plain CFR's average
after 100 iterations (alternating, uniform weights; `Tree.cfr`, checked by topic 08 against
`lab features`' cfr_nc_100).

Per game (one row), at that profile:
- topic 01's traits 1, 2, 3 and 5 (experiments/t01_profiles.py `traits`, vectorised here
  with the same definitions and thresholds): gap_near at 1e-2 and 1e-3, gap_median,
  gap_mean, belief_H, belief_Hn, evpi, evpi_max, support_played, support_wouldbe(_1e-2),
  mix_share, on_path;
- trait 4, topic 04's clairvoyant gain at the root with everything shown (G at WHEN = 0,
  WHAT = all: p's best response with perfect information minus its ordinary best response,
  both against the profile's other player, over the range), per player and summed;
- the profile's NashConv over the range (kept apart: topic 01 found it the strong cheap
  signal, and Phase 6 already has it among its probe features).

Trait 6 (coupling, luck share) comes from topics 07 and 08's files; for the 84 degenerate
games, which topic 07 did not measure, `coupling` below runs topic 07's own code
(experiments/t07_coupling.py `Game7`, `cfr_average`, `coupling`, `summarise`).

Writes results/t11-traits.csv (276 rows) and results/t11-coupling-degenerate.csv.
"""

import importlib.util
import os
import subprocess
import sys
import tempfile
import time
import ctypes
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
BELOW_NORMAL = 0x4000
ON_PATH = 1e-9
NEAR = (1e-2, 1e-3)
PLAYED = 1e-3


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


t08 = load_module("t08_noise", ROOT / "experiments" / "t08_noise.py")


def lower_priority():
    """Below-normal priority for this process (experiments/t05_hidden.py's fixed version: the
    handle typed as a pointer, or the call fails silently)"""
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


def traits(tree, sigma):
    """experiments/t01_profiles.py `traits`, vectorised over the flat tree"""
    pe = tree.pe(sigma)
    v = tree.up(pe, tree.leaf)          # P1's value at every node
    full = tree.down(pe)                # reach by everyone
    dec = np.nonzero(tree.dec)[0]
    inf_of = tree.infoset[dec]
    p_of = tree.kind[dec] - 2
    NI = tree.NI
    # w(h): reach by chance and the other player
    others = [tree.down(np.where(tree.eplayer == p, 1.0, pe)) for p in (0, 1)]
    w = np.where(p_of == 0, others[0][dec], others[1][dec])
    W = np.bincount(inf_of, w, minlength=NI)
    r = np.bincount(inf_of, full[dec], minlength=NI)
    nh = np.bincount(inf_of, minlength=NI)
    sign_inf = np.where(tree.player == 0, 1.0, -1.0)
    # every decision edge: its history's belief weight and the child's value in the actor's terms
    de = np.nonzero(tree.eplayer >= 0)[0]
    par = tree.eparent[de]
    inf_e = tree.infoset[par]
    q = sign_inf[inf_e] * v[tree.echild[de]]
    Q = np.bincount(tree.slot[de], w[np.searchsorted(dec, par)] * q, minlength=tree.NS)
    Wslot = W[tree.slot_inf]
    Q = np.where(Wslot > 0, Q / np.where(Wslot > 0, Wslot, 1.0), 0.0)
    best = np.full(NI, -np.inf)
    np.maximum.at(best, tree.slot_inf, Q)
    gap = (best[tree.slot_inf] - Q) / tree.range
    # sum_h b(h) max_a q(h, a)
    hmax = np.full(tree.n, -np.inf)
    np.maximum.at(hmax, par, q)
    bq = np.bincount(inf_of, w * hmax[dec], minlength=NI)
    with np.errstate(invalid="ignore", divide="ignore"):
        evpi = (bq / W - best) / tree.range
        b = w / W[inf_of]
        ent = np.bincount(inf_of, np.where(b > 0, -b * np.log(np.where(b > 0, b, 1.0)), 0.0), minlength=NI)
    entn = np.where(nh > 1, ent / np.log(np.maximum(nh, 2)), 0.0)
    na = tree.nact
    live = (W > 0) & (na >= 1)
    onp = live & (r > ON_PATH)
    probs_ok = sigma
    mixed_inf = np.bincount(tree.slot_inf, probs_ok >= 0.999, minlength=NI) == 0  # every action below 0.999
    played = np.bincount(tree.slot_inf, probs_ok > PLAYED, minlength=NI) / np.maximum(na, 1)
    wb = np.bincount(tree.slot_inf, gap < 1e-3, minlength=NI) / np.maximum(na, 1)
    wb2 = np.bincount(tree.slot_inf, gap < 1e-2, minlength=NI) / np.maximum(na, 1)
    # gaps: every action but one best one, at on-path infosets with two actions or more
    keep = onp[tree.slot_inf] & (na[tree.slot_inf] > 1)
    order = np.lexsort((gap, tree.slot_inf))
    first_of = np.zeros(tree.NS, dtype=bool)
    so = tree.slot_inf[order]
    first_of[order[np.r_[True, so[1:] != so[:-1]]]] = True  # the smallest gap (a best action) per infoset
    gaps = gap[keep & ~first_of]
    rr = r[onp]
    Wt = max(rr.sum(), 1e-300)
    out = {"on_path": int(onp.sum()), "mix_share": float(mixed_inf[onp].sum() / max(onp.sum(), 1))}
    for t in NEAR:
        out[f"gap_near_{t:g}"] = float((gaps < t).mean()) if len(gaps) else np.nan
    out["gap_median"] = float(np.median(gaps)) if len(gaps) else np.nan
    out["gap_mean"] = float(gaps.mean()) if len(gaps) else np.nan
    out.update({"belief_H": float((rr * ent[onp]).sum() / Wt), "belief_Hn": float((rr * entn[onp]).sum() / Wt),
                "evpi": float((rr * evpi[onp]).sum() / Wt), "evpi_max": float(evpi[onp].max()) if onp.any() else np.nan,
                "support_played": float((rr * played[onp]).sum() / Wt), "support_wouldbe": float((rr * wb[onp]).sum() / Wt),
                "support_wouldbe_1e-2": float((rr * wb2[onp]).sum() / Wt)})
    return out


def clairvoyant(tree, p, sigma):
    """p's best-response value with perfect information (max over children at each of p's
    nodes), in p's terms, against sigma's other player"""
    sign = 1.0 if p == 0 else -1.0
    pe = tree.pe(sigma)
    mine_node = tree.kind == 2 + p
    value = np.where(tree.kind == 0, sign * tree.value, 0.0)
    value[mine_node] = -np.inf
    mine_e = mine_node[tree.eparent]
    for lv in reversed(tree.levels):
        par, ch = tree.eparent[lv], tree.echild[lv]
        m = mine_e[lv]
        np.maximum.at(value, par[m], value[ch[m]])
        value += np.bincount(par[~m], pe[lv][~m] * value[ch[~m]], minlength=tree.n)
    return value[0]


def measure(name):
    lower_priority()
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        raw = t08.export(name, tmp)
    tree = t08.Tree(raw)
    avg, _ = tree.cfr(100)
    row = {"game": name, "nodes": tree.n, "range": tree.range, "nash_conv": tree.nash_conv(avg)}
    row.update(traits(tree, avg))
    for p in (0, 1):
        row[f"G_p{p + 1}"] = (clairvoyant(tree, p, avg) - tree.best_response(p, avg)) / tree.range
    row["G"] = row["G_p1"] + row["G_p2"]
    row["seconds"] = time.time() - t0
    return row


def coupling_one(name):
    lower_priority()
    t07 = load_module("t07_coupling", ROOT / "experiments" / "t07_coupling.py")
    t0 = time.time()
    try:
        g = t07.Game7(name)
        row = {"game": name, "infosets": int(sum(len(x.lens) for x in g.px)), "sequences": int(sum(x.n for x in g.px))}
        sig = t07.cfr_average(g, 100)
        row.update(t07.summarise(g, t07.coupling(g, sig), "cfr100"))
        row["seconds"] = time.time() - t0
        return row
    except Exception as exc:  # noqa: BLE001
        return {"game": name, "error": repr(exc)}


def main():
    jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    corpus = pd.read_csv(RESULTS / "e4-corpus.csv").sort_values("nodes", ascending=False)
    names = corpus.game.tolist()
    lower_priority()
    with Pool(jobs) as pool:
        rows = []
        for k, row in enumerate(pool.imap_unordered(measure, names, chunksize=1)):
            rows.append(row)
            if k % 20 == 0:
                print(f"  traits {k + 1}/{len(names)} {row['game']} {row['seconds']:.1f}s", flush=True)
        pd.DataFrame(rows).sort_values("game").to_csv(RESULTS / "t11-traits.csv", index=False)
        print("wrote results/t11-traits.csv", flush=True)
        t = pd.read_csv(RESULTS / "e4-targets.csv").groupby("game").degenerate.first()
        degen = [g for g in names if bool(t.get(g, False))]
        rows = []
        for k, row in enumerate(pool.imap_unordered(coupling_one, degen, chunksize=1)):
            rows.append(row)
            if k % 20 == 0:
                print(f"  coupling {k + 1}/{len(degen)} {row['game']}", flush=True)
        pd.DataFrame(rows).sort_values("game").to_csv(RESULTS / "t11-coupling-degenerate.csv", index=False)
        print("wrote results/t11-coupling-degenerate.csv", flush=True)


if __name__ == "__main__":
    main()
