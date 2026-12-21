"""Topic 12's follow-up 2: e10's root (P1's first decision) decomposed by team world

    python analysis/f12_root.py        (or: python analysis/f12_endgames.py root)

Reads e10's tree in the lab's format and each strategy over its action slots
(F:/claude-hdd-scratch/rust_mc_cfr-lab/f12/export, written by experiments/f12_endgames.py
`export` with pokesim-tabular's f08_export), and loads them with experiments/f08_endgame.py's
FastTree (vectorised passes; unchanged).

e10's root is a chance node, the deal: one team pair per Swampert fourth move (P1's team is
fixed; P2 sees its own). Its children are P1's first decision, one infoset of three histories.
Per world w (deal probability p_w) and root action a:

- local (topic 12's EVPI, `FullWidth::information`): q_w(a) = P1's value of a in world w with the
  strategy played below. EVPI(root) = sum_w p_w max_a q_w(a) - max_a sum_w p_w q_w(a); world w's
  share is p_w (max_a q_w(a) - q_w(a*)), a* the uninformed best action. Checked against the
  per-infoset file's evpi_team at the root.
- global (G for the team shown from P1's first decision, `revealed_best_response`): P1's best
  response with its infosets split by the world, against P2's strategy, against the plain best
  response; G = sum_w p_w (V_clair(w) - V_plain(w)) with V_plain(w) the plain best response's
  value in world w (each term is at least 0). Checked against the reveal report's G(team, 0).

P1's root actions are its legal choices in pokesim's order (moves by slot, then switches; a
set's moves are sorted by move id in the pool, crates/core/src/presets.rs `normalized_set`):
Gyarados (Lum Berry; Hydro Pump 55, Earthquake 88, Hidden Power Flying 243, Dragon Dance 364)
and the switch to Jolteon. The worlds are Swampert's fourth move, in the deal's order:
`position_candidates` sorts by pool count (Protect 6, Refresh 3, Ice Beam 2, as topic 05's
follow-up found); checked here against the deal's probabilities.

Writes results/f12-root.csv (per strategy, world and action) and appends a section to
results/f12-tables.md.
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
DATA = Path(os.environ.get("F12_DATA", r"F:\claude-hdd-scratch\rust_mc_cfr-lab\f12"))
EXPORT = DATA / "export"
RANGE = 2.0
ACTIONS = ["Hydro Pump", "Earthquake", "HP Flying", "Dragon Dance", "switch to Jolteon"]
WORLDS = ["Protect", "Refresh", "Ice Beam"]
WEIGHTS = np.array([6, 3, 2]) / 11


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


f08 = load("f08_experiment", ROOT / "experiments" / "f08_endgame.py")
fmt = load("t12_analysis", ROOT / "analysis" / "t12_endgames.py").fmt


def br_values(tree, p, sigma):
    """experiments/t08_noise.py Tree.best_response, returning every node's value (P1's terms)
    under p's best response and the best response's slots"""
    sign = 1.0 if p == 0 else -1.0
    mine = tree.eplayer == p
    pe = tree.pe(sigma)
    others = tree.down(np.where(mine, 1.0, pe))
    odn = tree.down_add(mine.astype(float))
    od = odn[tree.rep]
    br = sigma.copy()
    eh = np.nonzero(mine)[0]
    eh_od = od[tree.infoset[tree.eparent[eh]]]
    for d in range(int(eh_od.max()), -1, -1):
        v = tree.up(tree.pe(br), tree.leaf)
        sel = eh[eh_od == d]
        q = np.bincount(tree.slot[sel], others[tree.eparent[sel]] * sign * v[tree.echild[sel]], minlength=tree.NS)
        slots = np.unique(tree.slot[sel])
        inf = tree.slot_inf[slots]
        imax = np.full(tree.NI, -np.inf)
        np.maximum.at(imax, inf, q[slots])
        best = slots[q[slots] >= imax[inf]]
        _, firsts = np.unique(tree.slot_inf[best], return_index=True)
        br[slots] = 0.0
        br[best[firsts]] = 1.0
    return tree.up(tree.pe(br), tree.leaf), br


def worlds_of(tree):
    world = np.full(tree.n, -1, dtype=np.int64)
    for lv in tree.levels:
        par = tree.eparent[lv]
        world[tree.echild[lv]] = np.where(par == 0, tree.eact[lv], world[par])
    return world


def refined(arrays, world, p):
    """The tree with player p's infosets split by the world (the deal), and a map from its
    action slots to the original's"""
    nodes, children, chance, player = arrays
    inf = nodes["infoset"].astype(np.int64)
    dec = nodes["kind"] >= 2
    mine = nodes["kind"] == 2 + p
    comp = np.where(mine, inf * 8 + np.maximum(world, 0), inf * 8 + 7)
    uniq, new = np.unique(comp[dec], return_inverse=True)
    nodes2 = nodes.copy()
    ids = np.full(len(nodes), 0xFFFFFFFF, dtype=np.int64)
    ids[dec] = new
    nodes2["infoset"] = ids.astype(np.uint32)
    orig = uniq // 8
    tree2 = f08.FastTree((nodes2, children, chance, player[orig]))
    return tree2, orig


def info_keys(path):
    """the tree file's infoset keys (after the per-infoset players; src/lab/tree.rs `save`)"""
    data = np.fromfile(path, dtype=np.uint8)
    name_len, n, E, NI = np.frombuffer(data[8:40].tobytes(), dtype="<u8")
    at = 40 + int(name_len) + 17 * int(n) + 12 * int(E) + int(NI)
    return np.frombuffer(data[at:at + 8 * int(NI)].tobytes(), dtype="<u8")


def crawler_mixes(tree, labels):
    """the strategies' action probabilities at E16's crawlers and P1 cyclers (keys from
    results/f12-e10-drift.csv), against their EVPI team at each strategy"""
    drift = pd.read_csv(RES / "f12-e10-drift.csv")
    keys = info_keys(EXPORT / "e10.tree")
    pick = drift[drift.kind.isin(["crawler", "cycler"])].drop_duplicates(["infoset", "label"])
    first = pick.drop_duplicates("infoset")
    lines = ["\n### E16's crawlers and cyclers: the strategies' own play there\n",
             "Action probabilities (pokesim's order at the infoset) at each strategy, with the infoset's EVPI team (over the range) and own reach; "
             "infosets matched on keys.\n", "| infoset | class | P | label | own reach | cf reach | EVPI team | probabilities |", "|---|---|---|---|---|---|---|---|"]
    rows = []
    by_key = {int(k): i for i, k in enumerate(keys)}
    sigmas = {l: np.fromfile(EXPORT / f"e10-{l}.sigma", dtype="<f8") for l in labels}
    for _, r in first.sort_values(["kind", "player", "infoset"]).iterrows():
        k = int(r.key, 16) if isinstance(r.key, str) else int(r.key)
        i = by_key.get(k)
        if i is None or tree.player[i] != r.player - 1:
            continue
        sl = np.arange(tree.off[i], tree.off[i] + tree.nact[i])
        for label in labels:
            p = sigmas[label][sl]
            e = pick[(pick.infoset == r.infoset) & (pick.label == label)]
            ev = e.evpi_team.iloc[0] if len(e) else np.nan
            own = e.own_reach.iloc[0] if len(e) else np.nan
            cf = e.cf_reach.iloc[0] if len(e) else np.nan
            rows.append({"infoset": r.infoset, "kind": r.kind, "player": r.player, "label": label, "own_reach": own, "cf_reach": cf, "evpi_team": ev,
                         "probs": " ".join(f"{x:.3f}" for x in p)})
            lines.append(f"| {r.infoset} | {r.kind} | {r.player} | {label} | {fmt(own)} | {fmt(cf)} | {fmt(ev)} | {' '.join(f'{x:.3f}' for x in p)} |")
    return pd.DataFrame(rows), lines


def main():
    arrays = f08.load_arrays(EXPORT / "e10.tree")
    tree = f08.FastTree(arrays)
    assert tree.kind[0] == 1 and tree.nedges[0] == 3, "e10's root is the deal over three team pairs"
    hs = tree.echild[tree.first[0]:tree.first[0] + 3]
    pw = tree.cprob[tree.first[0]:tree.first[0] + 3]
    assert np.allclose(pw, WEIGHTS), f"deal probabilities {pw}"
    assert (tree.kind[hs] == 2).all() and len(set(tree.infoset[hs])) == 1, "P1's first decision is one infoset"
    I0 = tree.infoset[hs[0]]
    A = int(tree.nact[I0])
    assert A == len(ACTIONS), f"{A} actions at P1's root"
    slots = np.arange(tree.off[I0], tree.off[I0] + A)
    world = worlds_of(tree)
    tree2, orig = refined(arrays, world, 0)
    # the refined tree's slots in the original's: same infoset order within, action k -> k
    map2 = tree.off[orig[tree2.slot_inf]] + (np.arange(tree2.NS) - tree2.off[tree2.slot_inf])
    reveal = pd.read_csv(RES / "f12-g.csv") if (RES / "f12-g.csv").exists() else None
    labels = [p.name[len("e10-"):-len(".sigma")] for p in sorted(EXPORT.glob("e10-*.sigma"))]
    rows, lines = [], ["\n## Follow-up 2: e10's root by team world\n"]
    lines.append("P1's first decision (one infoset, three histories: Swampert's fourth move). q = P1's value (payoffs in [-1, 1]) of each root "
                 "action in each world with the strategy played below; clair = the same with P1's best response knowing the world "
                 "from the root on; plain BR = P1's plain best response. Shares and G over the range.\n")
    for label in labels:
        sigma = np.fromfile(EXPORT / f"e10-{label}.sigma", dtype="<f8")
        assert len(sigma) == tree.NS
        v = tree.up(tree.pe(sigma), tree.leaf)
        q = np.array([[v[tree.echild[tree.first[h] + a]] for a in range(A)] for h in hs])
        mix = sigma[slots]
        avg = pw @ q
        a_star = int(np.argmax(avg))
        best_w = q.argmax(axis=1)
        contrib = pw * (q.max(axis=1) - q[:, a_star])
        evpi = contrib.sum()
        # the same EVPI split against σ's own mix at the root (σ plays only actions within
        # rounding of the uninformed best, so the shares are tie-free): p_w (max_a q_w(a) - sum_a σ(a) q_w(a))
        mixc = pw * (q.max(axis=1) - q @ (mix / mix.sum()))
        # the value of knowing only whether Swampert has Protect (worlds {0} and {1, 2})
        binary = pw[0] * q[0].max() + (pw[1:] @ q[1:]).max() - avg.max()
        vp, brp = br_values(tree, 0, sigma)
        v2, br2 = br_values(tree2, 0, sigma[map2])
        G = float(pw @ (v2[hs] - vp[hs]))
        gterm = pw * (v2[hs] - vp[hs])
        clair_q = np.array([[v2[tree2.echild[tree2.first[h] + a]] for a in range(A)] for h in hs])
        plain_q = np.array([[vp[tree.echild[tree.first[h] + a]] for a in range(A)] for h in hs])
        plain_root = int(np.argmax(brp[slots]))
        # the local EVPI split against the plain best response's root action (the tie-break the solver's own BR makes)
        pbc = pw * (q.max(axis=1) - q[:, plain_root])
        clair_root = [int(np.argmax(br2[tree2.off[tree2.infoset[h]]:tree2.off[tree2.infoset[h]] + A])) for h in hs]
        check = ""
        if reveal is not None:
            r = reveal[(reveal.game == "e10") & (reveal.label == label) & (reveal.player == 1) & (reveal.shown == "team") & (reveal["when"].astype(str) == "0")]
            if len(r):
                check = f"; reveal report's G(team, 0) {r.G.iloc[0]:.6f}, here {G:.6f}; plain BR {r.br_plain.iloc[0]:.6f}, here {vp[0]:.6f}"
        dz = pd.read_csv(RES / "f12-depth0-infosets.csv.gz") if (RES / "f12-depth0-infosets.csv.gz").exists() else None
        if dz is not None:
            e = dz[(dz.game == "e10") & (dz.label == label) & (dz.player == 1) & (dz.depth == 0) & (dz.cf_reach > 0.999)]
            if len(e):
                check += f"; per-infoset file's EVPI team at the root {e.evpi_team.iloc[0]:.6f} (over the range), here {evpi / RANGE:.6f}"
        lines.append(f"\n**{label}**: σ's mix at the root: " + ", ".join(f"{ACTIONS[a]} {mix[a]:.3f}" for a in range(A) if mix[a] > 5e-4)
                     + f". Uninformed best action under σ below: {ACTIONS[a_star]} (gap to the next: {np.sort(avg)[-1] - np.sort(avg)[-2]:.1e}). "
                     f"Local EVPI {evpi / RANGE:.4f}; knowing only Protect or not: {binary / RANGE:.4f}; G(team, 0) {G / RANGE:.4f}{check}.\n")
        lines.append("| world | p | q: " + " | ".join(ACTIONS) + " | best | EVPI share against a* | against plain BR's action | against σ's mix | clair: " + " | ".join(ACTIONS) + " | clair best | G share | plain BR's value | clair value |")
        lines.append("|---|---|" + "---|" * A + "---|---|---|---|" + "---|" * A + "---|---|---|---|")
        for w in range(3):
            lines.append(f"| {WORLDS[w]} | {pw[w]:.3f} | " + " | ".join(f"{q[w, a]:+.4f}" for a in range(A)) + f" | {ACTIONS[best_w[w]]} | "
                         f"{contrib[w] / max(evpi, 1e-300):.3f} | {pbc[w] / max(pbc.sum(), 1e-300):.3f} | {mixc[w] / max(mixc.sum(), 1e-300):.3f} | " + " | ".join(f"{clair_q[w, a]:+.4f}" for a in range(A))
                         + f" | {ACTIONS[clair_root[w]]} | {gterm[w] / max(G, 1e-300):.3f} | {vp[hs[w]]:+.4f} | {v2[hs[w]]:+.4f} |")
            for a in range(A):
                rows.append({"label": label, "world": WORLDS[w], "p": pw[w], "action": ACTIONS[a], "sigma": mix[a], "q_local": q[w, a],
                             "q_plain_br": plain_q[w, a], "q_clair": clair_q[w, a], "best_local": ACTIONS[best_w[w]], "a_star": ACTIONS[a_star],
                             "evpi_share": contrib[w] / max(evpi, 1e-300), "evpi_share_mix": mixc[w] / max(mixc.sum(), 1e-300), "evpi_share_plain_br": pbc[w] / max(pbc.sum(), 1e-300),
                             "evpi_plain_br_range": pbc.sum() / RANGE,
                             "evpi_range": evpi / RANGE, "evpi_mix_range": mixc.sum() / RANGE, "evpi_binary_range": binary / RANGE,
                             "clair_best": ACTIONS[clair_root[w]],
                             "plain_br_root": ACTIONS[plain_root], "G_term_range": gterm[w] / RANGE, "G_range": G / RANGE,
                             "V_plain_w": vp[hs[w]], "V_clair_w": v2[hs[w]]})
        pavg = pw @ plain_q
        lines.append(f"\nPlain best response's root action: {ACTIONS[plain_root]}; its root actions' values (deal-weighted, best response below): "
                     + ", ".join(f"{ACTIONS[a]} {pavg[a]:+.6f}" for a in np.argsort(-pavg)[:3]) + ".")
        print("\n".join(lines[-6:]), flush=True)
    d = pd.DataFrame(rows)
    import gzip
    import shutil
    cm, clines = crawler_mixes(tree, [l for l in labels if l in set(pd.read_csv(RES / "f12-e10-drift.csv").label)])
    lines += clines
    for frame, name in ((d, "f12-root.csv"), (cm, "f12-crawler-mixes.csv")):
        frame.to_csv(RES / name, index=False, float_format="%.10g")
        with open(RES / name, "rb") as f, gzip.open(str(RES / name) + ".gz", "wb") as g:
            shutil.copyfileobj(f, g)
    md = RES / "f12-tables.md"
    old = md.read_text(encoding="utf-8") if md.exists() else ""
    marker = "\n## Follow-up 2"
    old = old[:old.index(marker)] if marker in old else old
    md.write_text(old + "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
