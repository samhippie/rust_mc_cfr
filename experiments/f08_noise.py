"""Topic 08's follow-ups: exact sampling-noise measures on the corpus, per infoset on E6's
ladder, and the `lab features` check of the four cfr100 mismatches

    python experiments/f08_noise.py corpus [JOBS]   follow-up 2: per game and profile, outcome and
                                                    external sampling's variances (none and oracle
                                                    baselines) and nodes per traversal
    python experiments/f08_noise.py infosets        follow-up 1: per infoset on E6's 15 ladder games
    python experiments/f08_noise.py probes          checks: es/predict with the strategy held for
                                                    10^6 samples against the exact ES oracle
    python experiments/f08_noise.py features        follow-up 5: `lab features` on the four games
                                                    whose cfr100 differed from topic 08's numpy CFR
    python experiments/f08_noise.py window          follow-up 1, after its verdict: E8's probe on E6's
                                                    ladder, seeds 1-8, windows 10^4, 10^5 and 10^6

Builds on experiments/t08_noise.py (loaded by its path: analysis/ has a module of the same
name), whose Tree, profiles and closed forms are reused unchanged. New here:

- External sampling with the oracle baseline. External sampling enumerates the traverser's
  actions and samples chance and the opponent on their own strategies. With a perfect
  baseline on every sampled edge, each estimated value is exact, so the only noise left is
  which history of an infoset the traversal reaches, and no two histories of one infoset are
  reached in the same traversal (they part at a chance or opponent node, which is sampled once).
  So slot (I, k)'s second moment is sum_{h in I} pi_o(h) (v(hk) - v(h))^2: outcome sampling's
  oracle formula with Q = 1.
- Per infoset, at a profile: the signal sum_k r(I, k)^2, and the outcome-sampling (epsilon 0.6)
  variances summed over I's actions with no baseline, the oracle baseline and topic 08's
  model of the predictive baseline (averaged over the probe's window, as there).

Writes results/f08-corpus.csv, results/f08-infosets.csv, results/f08-probe.csv,
results/f08-probe-window.csv and results/f08-features.csv. Every heavy process runs at below-normal priority.
"""

import importlib.util
import os
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
_spec = importlib.util.spec_from_file_location("t08_experiment", ROOT / "experiments" / "t08_noise.py")
t08 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t08)
LAB = t08.LAB
BELOW_NORMAL = 0x00004000
LADDER = pd.read_csv(RESULTS / "e8-probe.csv").game.drop_duplicates().tolist()


def lower_priority():
    t08.lower_priority()


# ---------------------------------------------------------------- closed forms


def slot_parts(tree, sigma, i, eps=t08.EPS):
    """Traverser i's per-slot pieces at sigma: the exact regret r, outcome sampling's
    second moments (no baseline; oracle), external sampling's oracle second moment"""
    pe = tree.pe(sigma)
    v = tree.up(pe, tree.leaf)
    sign = 1.0 if i == 0 else -1.0
    vi = sign * v
    mine = tree.eplayer == i
    s_slot = eps / tree.nact[tree.slot_inf] + (1 - eps) * sigma
    s_e = np.where(mine, s_slot[np.maximum(tree.slot, 0)], 1.0)
    po = tree.down(np.where(mine, 1.0, pe))
    Q = tree.down(np.where(mine, s_e, 1.0))
    eh = np.nonzero(mine)[0]
    par, ch, sl = tree.eparent[eh], tree.echild[eh], tree.slot[eh]
    sk = sigma[sl]
    r_e = vi[ch] - vi[par]
    r = np.bincount(sl, po[par] * r_e, minlength=tree.NS)
    m2o = np.bincount(sl, po[par] * r_e ** 2 / Q[par], minlength=tree.NS)
    m2es = np.bincount(sl, po[par] * r_e ** 2, minlength=tree.NS)
    wgt = np.where(mine, pe ** 2 / s_e, pe)
    W = tree.up(wgt, tree.leaf ** 2)
    Te = po[par] * W[ch] / (Q[par] * s_e[eh])
    S2 = np.bincount(par, sk ** 2 * Te, minlength=tree.n)[par]
    m2 = np.bincount(sl, (1 - sk) ** 2 * Te + S2 - sk ** 2 * Te, minlength=tree.NS)
    return dict(pe=pe, vi=vi, mine=mine, s_e=s_e, po=po, Q=Q, eh=eh, par=par, ch=ch, sl=sl, sk=sk,
                r=r, m2o=m2o, m2es=m2es, m2=m2, wgt=wgt)


def model_edges(tree, sigma, parts, N):
    """Topic 08's modelled predictive baseline after N traversals at sigma: per traverser
    edge, the at + below part of its variance (summed over the infoset's actions), weighted
    as in t08_noise.noise; the above part is the oracle's"""
    term = tree.kind == 0
    pe = tree.pe(sigma)
    eps = t08.EPS
    s_slot = eps / tree.nact[tree.slot_inf] + (1 - eps) * sigma
    sampled = []
    for j in (0, 1):
        m = tree.eplayer == j
        s = np.where(m, s_slot[np.maximum(tree.slot, 0)], 1.0)
        reach = tree.down(np.where(m, s, pe))
        sampled.append(np.log1p(-np.minimum(reach[tree.eparent] * np.where(m, s, pe), 1 - 1e-16)))
    p = parts
    logmiss = (N / 2) * (sampled[0] + sampled[1])
    c = -np.expm1(logmiss)
    xbar = tree.up(pe * c, term.astype(float))
    x = c * xbar[tree.echild]
    vi, wgt, eh, par, ch, sk = p["vi"], p["wgt"], p["eh"], p["par"], p["ch"], p["sk"]
    ve = vi[tree.echild]
    EB = (np.bincount(tree.eparent, wgt * (1 - x) * ve ** 2, minlength=tree.n)
          - np.bincount(tree.eparent, pe ** 2 * x * (1 - x) * ve ** 2, minlength=tree.n)
          - np.bincount(tree.eparent, pe * (1 - x) * ve, minlength=tree.n) ** 2)
    EB = np.where(term, 0.0, EB)
    Vx = tree.up(wgt, EB)
    na = tree.nact[tree.infoset[par]]
    cc = (1 - sk) ** 2 + (na - 1) * sk ** 2
    xa = x[eh]
    m = (1 - xa) * vi[ch]
    mbar = np.bincount(par, sk * m, minlength=tree.n)[par]
    s_eh = p["s_e"][eh]
    at = cc * (1 - xa) * vi[ch] ** 2 / s_eh - cc * xa * (1 - xa) * vi[ch] ** 2 - (m - mbar) ** 2
    below = cc / s_eh * Vx[ch]
    return p["po"][par] / p["Q"][par] * (at + below)


def game_measures(tree, sigma):
    """Totals over both players' slots, as `lab probe` sums them"""
    out = dict(signal=0.0, var_os=0.0, var_oracle=0.0, var_es_oracle=0.0)
    for i in (0, 1):
        p = slot_parts(tree, sigma, i)
        pm = tree.slot_player == i
        r2 = p["r"][pm] ** 2
        out["signal"] += r2.sum()
        out["var_os"] += (p["m2"][pm] - r2).sum()
        out["var_oracle"] += (p["m2o"][pm] - r2).sum()
        out["var_es_oracle"] += (p["m2es"][pm] - r2).sum()
    return out


def infoset_table(tree, sigma, grid):
    """Per infoset: player, actions, own reach, signal, outcome sampling's variance with no
    baseline, the oracle baseline and the modelled predictive baseline (window mean over grid)"""
    sig_inf = np.zeros(tree.NI)
    var_os = np.zeros(tree.NI)
    var_or = np.zeros(tree.NI)
    var_model = np.zeros(tree.NI)
    own_reach = np.zeros(tree.NI)
    pe = tree.pe(sigma)
    for i in (0, 1):
        p = slot_parts(tree, sigma, i)
        pm = tree.slot_player == i
        r2 = np.where(pm, p["r"] ** 2, 0.0)
        sig_inf += np.bincount(tree.slot_inf, r2, minlength=tree.NI)
        var_os += np.bincount(tree.slot_inf, np.where(pm, p["m2"], 0.0) - r2, minlength=tree.NI)
        vo = np.bincount(tree.slot_inf, np.where(pm, p["m2o"], 0.0) - r2, minlength=tree.NI)
        var_or += vo
        if grid:
            ys = []
            for N in grid:
                e = model_edges(tree, sigma, p, N)
                ys.append(np.bincount(tree.infoset[p["par"]], e, minlength=tree.NI))
            y = np.array(ys)
            x = np.array(grid, dtype=float)
            var_model += ((y[1:] + y[:-1]) / 2 * np.diff(x)[:, None]).sum(axis=0) / (x[-1] - x[0]) + vo
        reach = tree.down(np.where(tree.eplayer == i, pe, 1.0))
        dec = np.nonzero(tree.kind == 2 + i)[0]
        own_reach[tree.infoset[dec[::-1]]] = reach[dec[::-1]]
    if not grid:
        var_model[:] = np.nan
    return pd.DataFrame({"infoset": np.arange(tree.NI), "player": tree.player, "actions": tree.nact,
                         "own_reach": own_reach, "signal": sig_inf, "var_os": var_os, "var_oracle": var_or,
                         "var_model": var_model})


# ---------------------------------------------------------------- corpus (follow-up 2)


def corpus_one(name):
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        raw = t08.export(name, tmp)
    tree = t08.Tree(raw)
    rows = []
    for prof, sig in t08.profiles(tree).items():
        o = t08.noise(tree, sig, decompose=False)
        o2 = game_measures(tree, sig)
        row = {"game": name, "profile": prof, "nodes": tree.n, "range": tree.range}
        row.update({k: o[k] for k in ("signal", "var_os", "var_oracle", "var_es", "nodes_os", "nodes_es")})
        row["var_es_oracle"] = o2["var_es_oracle"]
        # the per-slot reimplementation against t08's totals
        row["check"] = max(abs(o2[k] - o[k]) / max(abs(o[k]), 1e-300) for k in ("signal", "var_os", "var_oracle"))
        rows.append(row)
    for r in rows:
        r["seconds"] = time.time() - t0
    return rows


def main_corpus(jobs):
    names = pd.read_csv(RESULTS / "e4-corpus.csv").game.tolist()
    size = pd.read_csv(RESULTS / "e4-corpus.csv").set_index("game").nodes.to_dict()
    names.sort(key=lambda x: -size.get(x, 0))
    out = []
    with Pool(jobs, initializer=lower_priority) as pool:
        for k, rows in enumerate(pool.imap_unordered(corpus_one, names, chunksize=1)):
            out.extend(rows)
            if k % 25 == 0:
                print(f"  {k + 1} of {len(names)} ({rows[0]['game']}, {rows[0]['seconds']:.0f}s)", flush=True)
    pd.DataFrame(out).sort_values(["game", "profile"]).to_csv(RESULTS / "f08-corpus.csv", index=False)
    print("wrote results/f08-corpus.csv")


# ---------------------------------------------------------------- per infoset (follow-up 1)


def infosets_one(name):
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        raw = t08.export(name, tmp)
    tree = t08.Tree(raw)
    frames = []
    for prof, sig in t08.profiles(tree).items():
        grid = t08.WINDOW0 if prof == "uniform" else t08.WINDOW10K
        d = infoset_table(tree, sig, grid)
        o = t08.noise(tree, sig, decompose=False, coverage=grid)
        model_total = t08.window_mean(o, grid)
        # the per-infoset sums against t08's totals
        d["check"] = max(abs(d.signal.sum() - o["signal"]) / o["signal"], abs(d.var_oracle.sum() - o["var_oracle"]) / o["var_oracle"],
                         abs(d.var_os.sum() - o["var_os"]) / o["var_os"], abs(d.var_model.sum() - model_total) / model_total)
        d.insert(0, "profile", prof)
        d.insert(0, "game", name)
        frames.append(d)
    print(f"  {name}: {tree.NI} infosets, {time.time() - t0:.0f}s", flush=True)
    return pd.concat(frames)


def main_infosets(jobs=4):
    with Pool(jobs, initializer=lower_priority) as pool:
        frames = list(pool.imap_unordered(infosets_one, LADDER, chunksize=1))
    d = pd.concat(frames).sort_values(["game", "profile", "infoset"])
    d.to_csv(RESULTS / "f08-infosets.csv", index=False)
    print(f"wrote results/f08-infosets.csv (max check {d.check.max():.1e})")


# ---------------------------------------------------------------- probes (checks)

CHECK_GAMES = t08.CHECK_GAMES


def main_probes():
    """`lab probe --est es/predict --warm 0 --samples 1000000` (uniform play held, the
    baseline learning from zero) and the same without a baseline, on topic 08's check games"""
    out = RESULTS / "f08-probe.csv"
    if out.exists():
        out.unlink()
    for est in ("es", "es/predict"):
        cmd = [LAB, "probe", "--games", ",".join(CHECK_GAMES), "--algos", "cfr", "--est", est, "--warm", "0",
               "--samples", "1000000", "--seeds", "1", "--jobs", "5", "--out", str(out)]
        subprocess.run(cmd, check=True, capture_output=True, creationflags=BELOW_NORMAL if os.name == "nt" else 0)
    # the exact values at uniform play beside them
    d = pd.read_csv(out)
    exact = {}
    for name in CHECK_GAMES:
        with tempfile.TemporaryDirectory() as tmp:
            tree = t08.Tree(t08.export(name, tmp))
        sig = tree.uniform()
        o = t08.noise(tree, sig, decompose=False)
        exact[name] = (o["var_es"], game_measures(tree, sig)["var_es_oracle"], o["signal"])
    d["exact_es"] = d.game.map(lambda g: exact[g][0])
    d["exact_es_oracle"] = d.game.map(lambda g: exact[g][1])
    d["exact_signal"] = d.game.map(lambda g: exact[g][2])
    d.to_csv(out, index=False)
    print("wrote results/f08-probe.csv")


def main_window():
    """Follow-up 1, after its verdict: E8's probe (`--est os:0.6/predict --warm 10000`, sampled
    CFR) on E6's ladder, seeds 1-8, with windows of 10,000 (E8's), 100,000 and 1,000,000
    samples, and 10,000,000 on the dice with 4-6 sides, 6- and 8-rank Leduc and 4-card Goofspiel. The seed sets the sampled CFR run, so the held strategy is the same for every
    window (the exact signal, printed by the probe, checks this); the longer windows let the
    predictive baseline settle at the held strategy, so the 10^6 window approaches the oracle
    ratio at the probe's own profile"""
    out = RESULTS / "f08-probe-window.csv"
    if out.exists():
        out.unlink()
    long = ["liars-dice:sides=4:dice=1-1:wild=1", "liars-dice:sides=5:dice=1-1:wild=1", "liars-dice:sides=6:dice=1-1:wild=1",
            "leduc:ranks=6", "leduc:ranks=8", "goofspiel:4:order=random:info=bids:payoff=points"]
    for samples, games in ((10_000, LADDER), (100_000, LADDER), (1_000_000, LADDER), (10_000_000, long)):
        cmd = [LAB, "probe", "--games", ",".join(games), "--algos", "cfr", "--est", "os:0.6/predict", "--warm", "10000",
               "--samples", str(samples), "--seeds", "1-8", "--jobs", "6", "--out", str(out)]
        t0 = time.time()
        subprocess.run(cmd, check=True, capture_output=True, creationflags=BELOW_NORMAL if os.name == "nt" else 0)
        print(f"  window {samples}: {time.time() - t0:.0f}s", flush=True)
    print("wrote results/f08-probe-window.csv")


# ---------------------------------------------------------------- lab features (follow-up 5)


def mismatches():
    """Corpus games where topic 08's numpy CFR-100 average and `lab features`' cfr_nc_100
    differ by more than 1e-6 (relative)"""
    g = pd.read_csv(RESULTS / "t08-games.csv.gz")
    c = g[g.profile == "cfr100"].set_index("game")
    feats = pd.read_csv(RESULTS / "features.csv").set_index("game")
    rel = (c.nash_conv / feats.cfr_nc_100.reindex(c.index)).dropna()
    return sorted(rel[abs(rel - 1) >= 1e-6].index)


def cfr_snap(tree, T, tol):
    """t08_noise.Tree.cfr with accumulated regrets of size below tol x range read as 0 when
    the strategy is formed; also counts the (slot, update) pairs whose sign that changes"""
    R = np.zeros(tree.NS)
    S = np.zeros(tree.NS)
    sig = tree.uniform()
    flips = 0
    for _ in range(T):
        for p in (0, 1):
            pm = tree.slot_player == p
            pe = tree.pe(sig)
            own = tree.down(np.where(tree.eplayer == p, pe, 1.0))
            S[pm] += own[tree.rep[tree.slot_inf[pm]]] * sig[pm]
            r = tree.regrets(p, sig, pe)
            R[pm] += r[pm]
            Rc = np.where(np.abs(R) < tol * tree.range, 0.0, R)
            flips += int(((R > 0) != (Rc > 0))[pm].sum())
            sig = np.where(pm, tree.normalise(np.maximum(Rc, 0.0)), sig)
    return tree.normalise(S), flips


def main_features():
    games = mismatches()
    print("games:", games)
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for scoring in ("plain", "precise"):
            for jobs in (1, 4):
                path = Path(tmp) / f"f-{scoring}-{jobs}.csv"
                cmd = [LAB, "features", *games, "--nc", scoring, "--jobs", str(jobs), "--out", str(path)]
                subprocess.run(cmd, check=True, capture_output=True, creationflags=BELOW_NORMAL if os.name == "nt" else 0)
                d = pd.read_csv(path)
                d["jobs"] = jobs
                d["scoring"] = scoring
                rows.append(d)
        for name in games:
            raw = t08.export(name, tmp)
            tree = t08.Tree(raw)
            avg, cur = tree.cfr(100)
            rows.append(pd.DataFrame([{"game": name, "scoring": "numpy (topic 08)", "jobs": 0,
                                       "cfr_nc_100": tree.nash_conv(avg), "cfr_nc_100_cur": tree.nash_conv(cur)}]))
            # rounding-level regrets: the same CFR with accumulated regrets under 1e-15 x range read as 0
            avg_s, flips = cfr_snap(tree, 100, 1e-15)
            rows.append(pd.DataFrame([{"game": name, "scoring": "numpy, regrets below 1e-15 x range read as 0", "jobs": 0,
                                       "cfr_nc_100": tree.nash_conv(avg_s), "flips": flips}]))
    d = pd.concat(rows, ignore_index=True)
    d.to_csv(RESULTS / "f08-features.csv", index=False)
    print("wrote results/f08-features.csv")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "corpus"
    if what == "corpus":
        main_corpus(int(sys.argv[2]) if len(sys.argv) > 2 else 6)
    elif what == "infosets":
        main_infosets()
    elif what == "probes":
        main_probes()
    elif what == "features":
        main_features()
    elif what == "window":
        main_window()
    else:
        sys.exit(__doc__)
