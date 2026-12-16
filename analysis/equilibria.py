"""Exact equilibria of small games by linear programming, to see why solvers stall on them

    python analysis/equilibria.py GAME...

Exports each game with `lab export`, builds the sequence form and solves it with scipy's
HiGHS. For each player it reports the game's value, and over the whole set of equilibrium
strategies (each sequence's probability minimised and maximised with the value held) which
sequences are fixed and which can move: a set that isn't a single point means the equilibrium
isn't unique. It also reports the actions that no equilibrium plays yet are as good as the
best at an infoset some equilibrium reaches (they break strict complementarity, which the
linear last-iterate rates of predictive methods assume).
"""

import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

ROOT = Path(__file__).resolve().parent.parent
LAB = str(ROOT / "target" / "release" / "lab")
TOL = 1e-9


def load(path):
    data = Path(path).read_bytes()
    assert data[:8] == b"CFRTREE1"
    name_len, num_nodes, num_edges, infosets = struct.unpack_from("<4Q", data, 8)
    at = 40 + name_len
    nodes = []
    first = 0
    for _ in range(num_nodes):
        kind, edges, infoset, value = struct.unpack_from("<BIId", data, at)
        at += 17
        nodes.append((kind, first, edges, infoset, value))
        first += edges
    children = list(struct.unpack_from(f"<{num_edges}I", data, at))
    at += 4 * num_edges
    chance = list(struct.unpack_from(f"<{num_edges}d", data, at))
    at += 8 * num_edges
    player = list(data[at:at + infosets])
    return nodes, children, chance, player


class SequenceForm:
    def __init__(self, nodes, children, chance, player):
        self.nodes, self.children, self.chance, self.player = nodes, children, chance, player
        # sequences per player: 0 is the empty one; (infoset, action) -> index
        self.seqs = [{None: 0}, {None: 0}]
        self.parent = [{}, {}]  # infoset -> parent sequence
        self.actions = {}  # infoset -> number of actions
        self.payoff = {}  # (s1, s2) -> chance-weighted P1 payoff
        self.walk(0, [0, 0], 1.0)

    def seq(self, p, infoset, k):
        key = (infoset, k)
        if key not in self.seqs[p]:
            self.seqs[p][key] = len(self.seqs[p])
        return self.seqs[p][key]

    def walk(self, i, last, reach):
        kind, first, edges, infoset, value = self.nodes[i]
        if kind == 0:
            key = (last[0], last[1])
            self.payoff[key] = self.payoff.get(key, 0.0) + reach * value
        elif kind == 1:
            for e in range(first, first + edges):
                if self.chance[e] > 0:
                    self.walk(self.children[e], last, reach * self.chance[e])
        else:
            p = kind - 2
            self.parent[p].setdefault(infoset, last[p])
            assert self.parent[p][infoset] == last[p], "imperfect recall"
            self.actions[infoset] = edges
            for k, e in enumerate(range(first, first + edges)):
                nxt = list(last)
                nxt[p] = self.seq(p, infoset, k)
                self.walk(self.children[e], nxt, reach)

    def constraints(self, p):
        """E x = e for player p's sequences"""
        n = len(self.seqs[p])
        infosets = sorted(self.parent[p])
        E = lil_matrix((1 + len(infosets), n))
        E[0, 0] = 1.0
        for row, inf in enumerate(infosets, start=1):
            E[row, self.parent[p][inf]] = -1.0
            for k in range(self.actions[inf]):
                E[row, self.seqs[p][(inf, k)]] = 1.0
        e = np.zeros(1 + len(infosets))
        e[0] = 1.0
        return E.tocsr(), e, infosets

    def matrix(self, p):
        """Player p's payoff matrix, rows p's sequences, columns the opponent's"""
        A = lil_matrix((len(self.seqs[p]), len(self.seqs[1 - p])))
        for (s1, s2), v in self.payoff.items():
            if p == 0:
                A[s1, s2] += v
            else:
                A[s2, s1] -= v
        return A.tocsr()

    def lp(self, p):
        """max_{x, q} e_o^T q s.t. F^T q - A^T x <= 0, E x = e, x >= 0: player p's maxmin"""
        E, e, _ = self.constraints(p)
        F, f, _ = self.constraints(1 - p)
        A = self.matrix(p)
        nx, nq = E.shape[1], F.shape[0]
        from scipy.sparse import hstack, csr_matrix
        A_ub = hstack([-A.T, F.T]).tocsr()
        b_ub = np.zeros(A_ub.shape[0])
        A_eq = hstack([E, csr_matrix((E.shape[0], nq))]).tocsr()
        bounds = [(0, None)] * nx + [(None, None)] * nq
        return A_ub, b_ub, A_eq, e, bounds, nx, f

    def solve(self, p):
        A_ub, b_ub, A_eq, b_eq, bounds, nx, f = self.lp(p)
        c = np.concatenate([np.zeros(nx), -f])
        r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        assert r.status == 0, r.message
        return -r.fun, r.x[:nx]

    def ranges(self, p, value):
        """Each sequence's least and greatest probability over p's equilibrium strategies"""
        A_ub, b_ub, A_eq, b_eq, bounds, nx, f = self.lp(p)
        from scipy.sparse import vstack, csr_matrix
        # keep the value: -f^T q <= -(value - tol)
        row = csr_matrix(np.concatenate([np.zeros(nx), -f]).reshape(1, -1))
        A_ub2 = vstack([A_ub, row]).tocsr()
        b_ub2 = np.concatenate([b_ub, [-(value - TOL)]])
        out = np.zeros((nx, 2))
        for s in range(nx):
            for j, sign in enumerate([1.0, -1.0]):
                c = np.zeros(A_ub2.shape[1])
                c[s] = sign
                r = linprog(c, A_ub=A_ub2, b_ub=b_ub2, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
                assert r.status == 0, r.message
                out[s, j] = sign * r.fun
        return out


def report(game):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tree.bin"
        subprocess.run([LAB, "export", game, str(path)], check=True, capture_output=True)
        sf = SequenceForm(*load(path))
    print(f"## {game}")
    for p in [0, 1]:
        value, x = sf.solve(p)
        rng = sf.ranges(p, value)
        names = {v: k for k, v in sf.seqs[p].items()}
        moving = [(names[s], rng[s]) for s in range(len(rng)) if rng[s, 1] - rng[s, 0] > 1e-6]
        print(f"P{p + 1}: value {value:+.9f}, {len(rng)} sequences, {len(moving)} not fixed by equilibrium")
        for (inf, k), (lo, hi) in moving:
            print(f"   infoset {inf} action {k}: {lo:.4f} to {hi:.4f}")
        # weak actions: no equilibrium plays them, but at an infoset some equilibrium reaches
        # they tie the best against the opponent's equilibrium strategy
        _, y = sf.solve(1 - p)
        A = sf.matrix(p).toarray()
        u = A @ y  # value to p of each of p's sequences against y (reach-weighted)
        weak = []
        for inf in sorted(sf.parent[p]):
            parent = sf.parent[p][inf]
            if rng[parent, 1] <= TOL:
                continue
            # an action's value: its own sequence's payoff plus the best continuation below
            vals = [continuation(sf, p, sf.seqs[p][(inf, k)], u) for k in range(sf.actions[inf])]
            best = max(vals)
            for k, v in enumerate(vals):
                s = sf.seqs[p][(inf, k)]
                if rng[s, 1] <= TOL and best - v < 1e-7 * max(1.0, abs(best)):
                    weak.append((inf, k, best - v))
        print(f"   unplayed actions as good as the best: {len(weak)}" + "".join(f"\n   infoset {i} action {k} (gap {g:.1e})" for i, k, g in weak))


def continuation(sf, p, s, u):
    """The most p gets from sequence s on: its own payoff plus the best below each infoset
    it leads to (reach-weighted by the opponent's strategy and chance)"""
    total = u[s]
    for inf, parent in sf.parent[p].items():
        if parent == s:
            total += max(continuation(sf, p, sf.seqs[p][(inf, k)], u) for k in range(sf.actions[inf]))
    return total


if __name__ == "__main__":
    for game in sys.argv[1:]:
        report(game)
