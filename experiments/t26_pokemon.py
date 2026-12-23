"""Topic 26, test 3: this topic's solver against the ML session's finished solves of e2v2, one endgame at a time (everything there is only read)

    python experiments/t26_pokemon.py [ENDGAME]        default: the smallest

The root's children are deals; the ones that share infosets belong to one endgame and are taken together.

Their tree, starting policies and solved strategies are files on the SSD. A decision point there is: player 1 chooses if it has a choice, then
player 2 without seeing it, then chance. An opponent without a decision gets no opt-out, as in their code.
"""
import json
import sys
import time

import numpy as np

import t26_turns as R

SRC = "D:/claud-ssd-scratch/pokesim-phasea/"
NETS = {"a04": "runs_e2v2-alpha0.4_final_ema.pt.npy", "anneal": "runs_e2v2-an-x25-p3_final_ema.pt.npy"}


def main(which=None):
    a = time.time()
    m = np.load(SRC + "e2v2-meta.npz")
    legal, player = m["legal"], m["player"]
    d = np.load(SRC + "e2v2-tree.npz")
    kind, row, value, first, num, child, prob, act = (d[k] for k in ("kind", "row", "value", "first_edge", "num_edges", "edge_child", "edge_prob", "edge_action"))
    N = len(kind)
    first, num = first.astype(np.int64), num.astype(np.int64)
    print(f"{N} nodes, {time.time() - a:.0f} s", flush=True)

    def edges(nodes):
        k = num[nodes]
        own = np.repeat(np.arange(len(nodes)), k)
        return first[nodes][own] + (np.arange(len(own)) - (np.cumsum(k) - k)[own]), own

    # the endgames: the root's children, joined where they share infosets
    top = child[first[0]:first[0] + num[0]]
    print("root", int(kind[0]), "children", len(top), "probabilities", prob[first[0]:first[0] + num[0]].round(4).tolist())
    trees = []
    for r in top:
        levels, f = [], np.array([r])
        while len(f):
            levels.append(f)
            e, _ = edges(f)
            f = child[e]
        trees.append(levels)
    seen = [np.unique(np.concatenate([row[x[kind[x] >= 2]] for x in L])) for L in trees]
    group = list(range(len(top)))
    for i in range(len(top)):
        for j in range(i):
            if len(np.intersect1d(seen[i], seen[j], assume_unique=True)):
                group = [group[j] if x == group[i] else x for x in group]
    groups = [[i for i in range(len(top)) if group[i] == u] for u in sorted(set(group))]
    size = [sum(len(x) for i in G for x in trees[i]) for G in groups]
    print("endgames (deals):", groups, "nodes", size)
    which = int(np.argmin(size)) if which is None else which
    G = groups[which]
    levels = [np.concatenate([trees[i][d] for i in G if d < len(trees[i])]) for d in range(max(len(trees[i]) for i in G))]
    share = {int(top[i]): float(prob[first[0] + i]) for i in G}
    nodes = np.concatenate(levels)
    pos = np.full(N, -1, np.int64)
    pos[nodes] = np.arange(len(nodes))                                                # breadth first, so children come after parents
    k, rw, val = kind[nodes], row[nodes].astype(np.int64), value[nodes]
    e, par = edges(nodes)
    ch, pr, ac = pos[child[e]], prob[e].astype(float), act[e].astype(np.int64)
    depth = np.repeat(np.arange(len(levels)), [len(x) for x in levels])
    lv = np.searchsorted(depth[par], np.arange(len(levels) + 1))
    parent = np.full(len(nodes), -1)
    parent[ch] = par
    ept = np.concatenate([[0], np.cumsum(num[nodes])])

    # decision points as turns
    pk = np.where(parent >= 0, k[np.maximum(parent, 0)], 1)
    root = np.nonzero((k >= 2) & (pk < 2))[0]
    rows, inv = np.unique(rw[k >= 2], return_inverse=True)
    inf = np.full(len(nodes), -1)
    inf[k >= 2] = inv
    nact = legal[rows].sum(1).astype(np.int32)
    off = np.concatenate([[0], np.cumsum(nact)]).astype(np.int64)
    place = np.cumsum(legal[rows], 1) - 1                                             # action column -> place in the infoset
    slot = np.where(k[par] >= 2, off[inf[par]] + place[inf[par], np.maximum(ac, 0)], -1)

    pl = (k[root] - 2).astype(np.int32)
    ne = ept[root + 1] - ept[root]
    f = np.concatenate([[0], np.cumsum(ne)])
    own = np.repeat(np.arange(len(root)), ne)
    ae = ept[root][own] + np.arange(len(own)) - f[own]                                # the acts' edges, by place in the infoset
    order = np.lexsort((slot[ae], own))
    ae = ae[order]
    c = ch[ae]
    reply = (k[c] == 3) & (pl[own] == 0)
    J = np.where(reply, inf[c], -1).astype(np.int32)
    ke = np.where(reply, ept[c + 1] - ept[c], 1)
    af = np.concatenate([[0], np.cumsum(ke)])
    oa = np.repeat(np.arange(len(c)), ke)
    x = np.arange(len(oa)) - af[oa]
    ee = np.where(reply[oa], ept[c][oa] + x, -1)
    # replies in slot order
    ee = ee[np.lexsort((np.where(ee >= 0, slot[ee], 0), oa))]
    post = np.where(ee >= 0, ch[ee], c[oa])
    print(f"endgame {which}: {len(root)} decision points, {len(rows)} infosets, {len(post)} entries, {time.time() - a:.0f} s", flush=True)

    ids = np.nonzero(legal.sum(1) >= 2)[0]                                            # their files' rows
    place_of = np.searchsorted(ids, rows)
    pick = np.nonzero(nact >= 2)[0]
    S = np.arange(off[-1])
    slot_inf = np.repeat(np.arange(len(rows)), nact)
    slot_col = np.nonzero(legal[rows])[1]
    who = player[rows]
    for name in ("eq", "a04", "anneal"):
        p = m["eq"] if name == "eq" else np.load(SRC + "probs/" + NETS[name], mmap_mode="r")
        p = np.where(legal[rows], np.maximum(np.asarray(p[rows], np.float64), 0), 0)
        s = (p / p.sum(1, keepdims=True))[slot_inf, slot_col]
        pe = np.where(slot >= 0, s[np.maximum(slot, 0)], pr)
        v = np.where(k == 0, val, 0.0).astype(float)
        cr, r1, r2 = np.ones(len(nodes)), np.ones(len(nodes)), np.ones(len(nodes))
        cr[:len(G)] = [share[int(x)] for x in nodes[:len(G)]]
        for i in range(len(levels)):
            q = slice(lv[i], lv[i + 1])
            pp, cc, kk = par[q], ch[q], k[par[q]]
            cr[cc], r1[cc], r2[cc] = cr[pp] * np.where(kk == 1, pe[q], 1), r1[pp] * np.where(kk == 2, pe[q], 1), r2[pp] * np.where(kk == 3, pe[q], 1)
        for i in reversed(range(len(levels))):
            q = slice(lv[i], lv[i + 1])
            v += np.bincount(par[q], pe[q] * v[ch[q]], minlength=len(nodes))
        V = np.ascontiguousarray(v[post])
        me, op = np.where(pl == 0, r1[root], r2[root]), np.where(pl == 0, r2[root], r1[root])
        top_ = np.zeros(len(rows))
        np.maximum.at(top_, slot_inf, s)
        A = np.maximum(s, 1e-12 * top_[slot_inf])
        logA = np.log(A / np.bincount(slot_inf, A)[slot_inf])
        for var, eta in (("joint", 10.0), ("gadget", 100.0), ("joint", 100.0)):
            f_ = np.load(SRC + f"jobs/{name}__{var}__{eta:g}.npz")
            theirs = f_["S"][place_of[pick]].astype(float)
            out = s.copy()
            b = time.time()
            for mode in ((0,) if var == "joint" else (1, 2)):
                NI = len(rows)
                first_reply = np.where(np.diff(f) > 0, J[f[:-1]], -1)                  # one reply infoset per decision point here
                K = np.where(pl == mode - 1, first_reply, inf[root]) if mode else np.full(len(root), -1)
                new, follow, info = s.copy(), np.zeros(NI), np.zeros(6)
                R.core("turn_solve", len(root), pl, R.i4(inf[root]), R.i4(K), R.i8(f), J, R.i8(af), V, np.ascontiguousarray(cr[root] * op), np.ascontiguousarray(cr[root] * me),
                       NI, R.i8(off), nact, NI, logA, s, mode, eta, 1.0, 1e-9, 100000, new, follow, info)
                out = new if mode == 0 else np.where(who[slot_inf] == mode - 1, new, out)
            mine = np.zeros((len(rows), 10))
            mine[slot_inf, slot_col] = out
            start = np.zeros((len(rows), 10))
            start[slot_inf, slot_col] = s
            diff, moved = np.abs(mine[pick] - theirs).max(1), np.abs(start[pick] - theirs).max(1)
            big = np.quantile(diff, [0.5, 0.9, 0.99, 1])
            print(f"{name} {var} {eta:g}: {len(pick)} infosets with a choice; largest difference per infoset, median {big[0]:.1e}, 90% {big[1]:.1e}, 99% {big[2]:.1e}, worst {big[3]:.1e}; "
                  f"over 0.01: {(diff > .01).sum()}. Their solve moved the policy by {np.median(moved):.1e} in the median, over 0.01 at {(moved > .01).sum()}. "
                  f"Theirs: {json.loads(str(f_['meta']))['solve']}. {time.time() - b:.0f} s, units over tolerance {int(info[1])}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
