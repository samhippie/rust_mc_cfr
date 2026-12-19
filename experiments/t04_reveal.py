"""Topic 04: the value of revealing hidden information (Delta v) and its clairvoyant bound (G)

    python experiments/t04_reveal.py cases            the test cases (minipoker, discretised one-card poker,
                                                      Aumann-Maschler repeated games)
    python experiments/t04_reveal.py corpus [JOBS]    the 136 LP games (default 6 processes)
    python experiments/t04_reveal.py extra [JOBS]     P4's extra games (Kuhn, Leduc, Goofspiel info=winners/bids)

The refined game Gamma_S comes from the lab's transform `refine:PLAYER:WHEN[:WHAT]`
(src/lab/transform.rs): the same tree, with PLAYER's infosets split by the hidden state at
its decisions WHEN and after, the other player's infosets unchanged. Everything else is
Python on the exported trees (`lab export`), reusing topic 01's loaders (experiments/
t01_profiles.py) and analysis/equilibria.py's sequence-form LP.

For player i, a refinement S, the opponent o:
- dv = v_i(Gamma_S) - v_i(Gamma): i's maxmin LP on the refined tree, minus the original's.
- G(y) = BR_i(Gamma_S, y) - BR_i(Gamma, y) for the opponent's plan y, carried to the refined
  tree through the nodes (the opponent's sequences are the same). At y = the LP's vertex
  equilibrium (star), topic 01's interior equilibrium (star_int, support = union of all
  equilibria's supports), plain CFR's average after 100 iterations (cfr100) and `pdcfr+`'s
  last iterate after 100 (pdcfr100), all from experiments/t01_profiles.py.
- G_min = min over the opponent's equilibrium strategies of G: one LP, the opponent's maxmin
  LP on the refined tree with the original game's guarantee (within 1e-9 of the range of
  its value) added as a constraint on the same y.
- A check of the Rust transform: for WHAT = all at WHEN = 0, the clairvoyant best response
  is also computed directly on the original tree (max over children at each of i's nodes),
  `check_pi` is the difference.

The bound is 0 <= dv <= G_min <= G(star), G(star_int).

corpus: for each game and player, WHEN = 0, 1, .., D-1 (D = the most decisions i makes on a
path) and e1, .., e(D-1) with WHAT = all, plus WHAT = chance and past at WHEN = 0; and the
game with both players refined at the root (all), for the theory question. Writes
results/t04-reveal.csv (one row per game, player, refinement), results/t04-infosets.csv (per
infoset at star and star_int: reach, belief entropy, local EVPI, support; keyed by game,
profile, player 1/2 and the tree's infoset number as results/t02-infosets.csv is) and
results/t04-games.csv.
"""

import ctypes
import importlib.util
import os
import struct
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import equilibria  # noqa: E402
import prototype  # noqa: E402

_spec = importlib.util.spec_from_file_location("t01_experiment", ROOT / "experiments" / "t01_profiles.py")
t01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t01)

LAB = str(ROOT / "target-alt2" / "release" / "lab")
equilibria.LAB = LAB
t01.LAB = LAB
RESULTS = ROOT / "results"
SLACK = 1e-9  # of the range: the opponent's equilibrium set, as topics 01 and 02 take it
HIGHS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
BELOW_NORMAL = 0x4000
MAX_SEQS = 60000  # refined games with more sequences for i are skipped (recorded)


def lower_priority():
    if os.name == "nt":
        kernel = ctypes.WinDLL("kernel32")
        # the pseudo-handle needs its pointer type, or the call fails silently
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), BELOW_NORMAL)


# ---------------------------------------------------------------- writing trees


class Writer:
    """Python's copy of the lab's tree Builder: add a node, then each child in preorder"""

    def __init__(self):
        self.nodes, self.children, self.chance = [], [], []
        self.ids, self.info_player, self.info_key = {}, [], []

    def _add(self, kind, infoset, edges, value):
        self.nodes.append([kind, edges, infoset, value, len(self.children)])
        self.children.extend([0] * edges)
        return len(self.nodes) - 1

    def terminal(self, value):
        node = self._add(0, 0xFFFFFFFF, 0, float(value))
        return node

    def chance_node(self, probs):
        node = self._add(1, 0xFFFFFFFF, len(probs), 0.0)
        self.chance.extend(probs)
        return node

    def decision(self, player, key, actions):
        if (player, key) not in self.ids:
            self.ids[(player, key)] = len(self.info_player)
            self.info_player.append(player)
            self.info_key.append(key)
        node = self._add(2 + player, self.ids[(player, key)], actions, 0.0)
        self.chance.extend([0.0] * actions)
        return node

    def link(self, node, k, child):
        self.children[self.nodes[node][4] + k] = child

    def save(self, path, name):
        out = bytearray(b"CFRTREE1")
        nb = name.encode()
        out += struct.pack("<4Q", len(nb), len(self.nodes), len(self.children), len(self.info_player))
        out += nb
        for kind, edges, infoset, value, _ in self.nodes:
            out += struct.pack("<BIId", kind, edges, infoset, value)
        out += struct.pack(f"<{len(self.children)}I", *self.children)
        out += struct.pack(f"<{len(self.chance)}d", *self.chance)
        out += bytes(self.info_player)
        out += struct.pack(f"<{len(self.info_key)}Q", *self.info_key)
        Path(path).write_bytes(bytes(out))


def minipoker(w):
    """Dreef & Borm's 3-card minipoker: ante 1, P1 bets 1 or passes (a showdown), P2 calls or folds"""
    deals = [(a, b) for a in range(3) for b in range(3) if a != b]
    root = w.chance_node([1.0 / len(deals)] * len(deals))
    for k, (a, b) in enumerate(deals):
        win = 1 if a > b else -1
        d1 = w.decision(0, 100 + a, 2)
        w.link(root, k, d1)
        w.link(d1, 0, w.terminal(win))  # pass
        d2 = w.decision(1, 200 + b, 2)  # bet
        w.link(d1, 1, d2)
        w.link(d2, 0, w.terminal(1))  # fold
        w.link(d2, 1, w.terminal(2 * win))  # call


def one_card(w, n):
    """Dreef, Borm & van der Genugten's continuous one-card poker, hands independent and
    uniform on n levels (ties split): ante 1, P1 bets 1 or passes (a showdown), P2 calls or folds"""
    root = w.chance_node([1.0 / n ** 2] * n ** 2)
    for k in range(n * n):
        a, b = divmod(k, n)
        win = (a > b) - (a < b)
        d1 = w.decision(0, 100 + a, 2)
        w.link(root, k, d1)
        w.link(d1, 0, w.terminal(win))
        d2 = w.decision(1, 100000 + b, 2)
        w.link(d1, 1, d2)
        w.link(d2, 0, w.terminal(1))
        w.link(d2, 1, w.terminal(2 * win))


def repeated(w, matrices, prior, stages):
    """A zero-sum game repeated `stages` times, the state (which matrix) drawn by chance and
    seen by nobody; each stage P1 then P2 picks (P2 doesn't see P1's pick), both see the
    picks afterwards but not the payoffs; the payoff is the stage average"""
    rows, cols = matrices[0].shape
    root = w.chance_node(list(prior))

    def stage(state, history, t, total):
        if t == stages:
            return w.terminal(total / stages)
        d1 = w.decision(0, hash(("p1", history)) & 0xFFFFFFFFFFFF, rows)
        for r in range(rows):
            d2 = w.decision(1, hash(("p2", history)) & 0xFFFFFFFFFFFF, cols)
            w.link(d1, r, d2)
            for c in range(cols):
                w.link(d2, c, stage(state, history + ((r, c),), t + 1, total + matrices[state][r, c]))
        return d1

    for s in range(len(matrices)):
        w.link(root, s, stage(s, (), 0, 0.0))


# ---------------------------------------------------------------- loading


def export(name):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tree.bin"
        r = subprocess.run([LAB, "export", name, str(path)], capture_output=True, text=True,
                           creationflags=BELOW_NORMAL if os.name == "nt" else 0)
        if r.returncode != 0:
            raise RuntimeError(f"lab export {name}: {r.stderr.strip()[:300]}")
        return equilibria.load(path)


def make_game(name, raw):
    tree = t01.Tree(raw)
    game = prototype.Game.__new__(prototype.Game)
    game.name = name
    game.sf = equilibria.SequenceForm(*raw)
    game.A = game.sf.matrix(0).toarray()
    game.tp = [prototype.Treeplex(game.sf, 0), prototype.Treeplex(game.sf, 1)]
    game.range = tree.range
    return tree, game


def own_depths(tree):
    """The most decisions each player makes on a path from the root (forced moves, with one
    action, don't count: as `refine` counts them)"""
    n = tree.n
    best = np.zeros((n, 2), dtype=np.int64)
    for i in range(n - 1, -1, -1):
        k = tree.edges[i]
        if k:
            ch = tree.children[tree.first[i]:tree.first[i] + k]
            best[i] = best[ch].max(axis=0)
        if tree.kind[i] >= 2 and k > 1:
            best[i, tree.kind[i] - 2] += 1
    return int(best[0, 0]), int(best[0, 1])


class Original:
    """A game with its equilibria and profiles, measured against its refinements"""

    def __init__(self, name, rough=True):
        self.name = name
        self.raw = export(name)
        self.tree, self.game = make_game(name, self.raw)
        g, sf, span = self.game, self.game.sf, self.tree.range
        self.span = span
        self.values, self.star, self.star_int = [], [], []
        for p in (0, 1):
            v, x = sf.solve(p)
            self.values.append(v)
            x = t01.clean(g.tp[p], np.maximum(x, 0.0), 1e-12)
            self.star.append(x)
            xi, _, _ = t01.interior(sf, p, v, x, span)
            self.star_int.append(t01.clean(g.tp[p], xi, 0.0))
        self.profiles = {"star": self.star, "star_int": self.star_int}
        if rough:
            self.profiles["cfr100"] = t01.cfr_averages(g, {100})[100]
            self.profiles["pdcfr100"] = t01.pdcfr_last(g, 100)
        self.A = [sf.matrix(0), sf.matrix(1)]
        self.depths = own_depths(self.tree)

    def br(self, p, y):
        return self.game.tp[p].best(self.A[p] @ y)

    def clairvoyant_direct(self, p, y):
        """p's best response with perfect information, on the original tree"""
        t = self.tree
        o = 1 - p
        sigma = dict(zip(self.game.tp[o].ids, self.game.tp[o].behaviour(y)))
        pe = t.edge_probs(sigma)
        sign = 1.0 if p == 0 else -1.0
        mine = t.kind == 2 + p
        value = np.where(t.kind == 0, sign * t.value, 0.0)
        value[mine] = -np.inf
        pk = mine[t.eparent]
        for lv in reversed(t.levels):
            par, ch = t.eparent[lv], t.children[lv]
            m = pk[lv]
            np.maximum.at(value, par[m], value[ch[m]])
            np.add.at(value, par[~m], pe[lv][~m] * value[ch[~m]])
        return value[0]

    def refine(self, p, when, what):
        """The measures for p shown WHAT at WHEN"""
        spec = f"{self.name}+refine:{p + 1}:{when}:{what}"
        t0 = time.time()
        raw = export(spec)
        nodes = raw[0]
        assert len(nodes) == len(self.raw[0])
        for a, b in zip(nodes[:50], self.raw[0][:50]):
            assert (a[0], a[2], a[4]) == (b[0], b[2], b[4])
        inf_map = {}
        for (kind, _, _, inf, _), (_, _, _, inf0, _) in zip(nodes, self.raw[0]):
            if kind >= 2:
                inf_map.setdefault(inf, inf0)
        sf_r = equilibria.SequenceForm(*raw)
        o = 1 - p
        sf = self.game.sf
        row = {"game": self.name, "player": p + 1, "when": str(when), "what": what,
               "seqs": len(sf.seqs[p]), "seqs_refined": len(sf_r.seqs[p]),
               "infosets": len(sf.parent[p]), "infosets_refined": len(sf_r.parent[p])}
        if len(sf_r.seqs[p]) > MAX_SEQS:
            row["skipped"] = True
            return row
        # the opponent's sequences, refined numbering -> original
        n_or, n_o = len(sf_r.seqs[o]), len(sf.seqs[o])
        cols = np.zeros(n_or, dtype=np.int64)
        for key, s in sf_r.seqs[o].items():
            cols[s] = 0 if key is None else sf.seqs[o][(inf_map[key[0]], key[1])]
        P = csr_matrix((np.ones(n_or), (np.arange(n_or), cols)), shape=(n_or, n_o))
        row["opp_identity"] = bool(n_or == n_o and (cols == np.arange(n_o)).all())
        tp_r = prototype.Treeplex(sf_r, p)
        A_r = sf_r.matrix(p)
        span = self.span
        for prof, plans in self.profiles.items():
            y = plans[o]
            row[f"G_{prof}"] = (tp_r.best(A_r @ (P @ y)) - self.br(p, y)) / span
        if when in (0, "0") and what == "all":
            y = self.star[o]
            row["check_pi"] = (self.clairvoyant_direct(p, y) - tp_r.best(A_r @ (P @ y))) / span
        v_r, _ = sf_r.solve(p)
        row["dv"] = (v_r - self.values[p]) / span
        row["G_min"] = (self.g_min(p, sf_r, P) - self.values[p]) / span
        row["seconds"] = time.time() - t0
        return row

    def g_min(self, p, sf_r, P):
        """min over the opponent's equilibrium strategies y of p's best-response value in the
        refined game"""
        o = 1 - p
        sf = self.game.sf
        E_o, e_o, _ = sf.constraints(o)
        F, f, _ = sf.constraints(p)
        F_r, f_r, _ = sf_r.constraints(p)
        A_o = sf.matrix(o)       # o's payoff, rows o's sequences, columns p's
        A_or = sf_r.matrix(o)
        n_y, n_qr, n_q = E_o.shape[1], F_r.shape[0], F.shape[0]
        z = lambda r, c: csr_matrix((r, c))  # noqa: E731
        top = hstack([-(A_or.T @ P), F_r.T, z(F_r.shape[1], n_q)])
        mid = hstack([-A_o.T, z(F.shape[1], n_qr), F.T])
        val = hstack([z(1, n_y), z(1, n_qr), csr_matrix(-f.reshape(1, -1))])
        A_ub = vstack([top, mid, val]).tocsr()
        v_o = self.values[o]
        b_ub = np.concatenate([np.zeros(top.shape[0] + mid.shape[0]), [-(v_o - SLACK * self.span)]])
        A_eq = hstack([E_o, z(E_o.shape[0], n_qr + n_q)]).tocsr()
        c = np.concatenate([np.zeros(n_y), -f_r, np.zeros(n_q)])
        bounds = [(0, None)] * n_y + [(None, None)] * (n_qr + n_q)
        r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=e_o, bounds=bounds, method="highs", options=HIGHS)
        assert r.status == 0, r.message
        return r.fun  # = -(o's best guarantee in the refined game) = p's least best response

    def infoset_rows(self):
        rows = []
        for prof in ("star", "star_int"):
            sigma = t01.to_sigma(self.game, self.profiles[prof])
            _, per = t01.traits(self.tree, sigma)
            si = t01.to_sigma(self.game, self.star_int)
            for inf, (r, g, H, evpi, probs) in per.items():
                p = int(self.tree.player[inf])
                rows.append({"game": self.name, "profile": prof, "player": p + 1, "infoset": inf,
                             "actions": len(probs), "histories": len(self.tree.histories[inf]), "reach": r,
                             "belief_H": H, "evpi": evpi, "support": int((probs > t01.SUPPORT).sum()),
                             "support_int": int((si[inf] > t01.SUPPORT).sum()), "gap_max": float(g.max())})
        return rows


def ladder(depth):
    """The WHENs for a player making at most `depth` decisions on a path"""
    return [str(d) for d in range(depth)] + [f"e{h}" for h in range(1, depth)]


def measure(name, extra_modes=("chance", "past")):
    t0 = time.time()
    try:
        g = Original(name)
    except Exception as e:  # noqa: BLE001
        return [], [], {"game": name, "error": repr(e)[:300]}
    rows = []
    for p in (0, 1):
        configs = [(w, "all") for w in ladder(g.depths[p])] + [("0", m) for m in extra_modes]
        for when, what in configs:
            try:
                r = g.refine(p, when, what)
            except Exception as e:  # noqa: BLE001
                r = {"game": name, "player": p + 1, "when": when, "what": what, "error": repr(e)[:300]}
            r["depth"] = g.depths[p]
            rows.append(r)
    info = g.infoset_rows()
    game_row = {"game": name, "range": g.span, "value": g.values[0] / g.span, "depth_p1": g.depths[0],
                "depth_p2": g.depths[1], "seqs_p1": len(g.game.sf.seqs[0]), "seqs_p2": len(g.game.sf.seqs[1])}
    # both players shown everything at the root: the perfect-information version's value
    try:
        raw = export(f"{name}+refine:1:0+refine:2:0")
        sf_b = equilibria.SequenceForm(*raw)
        if len(sf_b.seqs[0]) <= MAX_SEQS and len(sf_b.seqs[1]) <= MAX_SEQS:
            game_row["value_both"] = sf_b.solve(0)[0] / g.span
    except Exception as e:  # noqa: BLE001
        game_row["both_error"] = repr(e)[:300]
    game_row["seconds"] = time.time() - t0
    return rows, info, game_row


def run(games, jobs, prefix):
    print(f"{len(games)} games, {jobs} processes", flush=True)
    with Pool(jobs, initializer=lower_priority) as pool:
        out = []
        for k, res in enumerate(pool.imap_unordered(measure, games, chunksize=1)):
            out.append(res)
            print(f"{k + 1}/{len(games)} {res[2]['game']} {res[2].get('seconds', float('nan')):.1f}s", flush=True)
    pd.DataFrame([r for rows, _, _ in out for r in rows]).to_csv(RESULTS / f"{prefix}-reveal.csv", index=False)
    pd.DataFrame([r for _, info, _ in out for r in info]).to_csv(RESULTS / f"{prefix}-infosets.csv", index=False)
    pd.DataFrame([g for _, _, g in out]).to_csv(RESULTS / f"{prefix}-games.csv", index=False)
    print(f"wrote results/{prefix}-reveal.csv, -infosets.csv, -games.csv")


# ---------------------------------------------------------------- the test cases


def cases():
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        def case(label, build, whats=("all",), rough=False, threshold=None):
            w = Writer()
            build(w)
            path = Path(tmp) / (label.replace(":", "-").replace("=", "") + ".bin")
            w.save(path, label)
            g = Original(f"file:{path}", rough=rough)
            if threshold is not None:
                # the published equilibrium's P2: call when the hand's level is above the
                # threshold (G = 0.24 in the continuous game)
                n = threshold[0]
                level = {w.ids[(1, 100000 + b)]: (b + 0.5) / n for b in range(n)}
                sigma = [np.array([0.0, 1.0]) if level[inf] > threshold[1] else np.array([1.0, 0.0]) for inf in g.game.tp[1].ids]
                g.profiles["published"] = [g.star[0], g.game.tp[1].plan(sigma)]
                g.published_br = g.br(0, g.profiles["published"][1])
            for p in (0, 1):
                for what in whats:
                    r = g.refine(p, "0", what)
                    r.update({"case": label, "value": g.values[0], "range": g.span})
                    if threshold is not None:
                        r["published_br_p1"] = g.published_br
                    # back to the game's own units
                    for k in [c for c in r if c.startswith("G_") or c in ("dv",)]:
                        r[k] = r[k] * g.span
                    r.pop("game")
                    rows.append(r)
                    print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()
                           if k in ("case", "player", "what", "value", "dv", "G_min", "G_star", "G_star_int", "G_published", "published_br_p1", "check_pi")}, flush=True)

        case("minipoker", minipoker)
        for n in (10, 20, 40, 80):
            case(f"one-card:{n}", lambda w, n=n: one_card(w, n), threshold=(n, 0.4))
        # Aumann & Maschler's examples (book, ch. 1): P1 is shown the state (WHAT = chance);
        # the uninformed game's value is u(p) at every length
        am1 = [np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([[0.0, 0.0], [0.0, 1.0]])]
        am2 = [np.array([[4.0, 0.0, 2.0], [4.0, 0.0, -2.0]]), np.array([[0.0, 4.0, -2.0], [0.0, 4.0, 2.0]])]
        for label, mats, most in (("am1", am1, 5), ("am2", am2, 4)):
            for n in range(1, most + 1):
                case(f"{label}:stages={n}", lambda w, m=mats, n=n: repeated(w, m, (0.5, 0.5), n), whats=("chance",))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "t04-cases.csv", index=False)
    print("wrote results/t04-cases.csv")


EXTRA = ["kuhn", "leduc", "goofspiel:3:info=winners", "goofspiel:4:info=winners", "goofspiel:3", "goofspiel:4",
         "goofspiel:3:info=winners:order=random", "liars-dice:sides=3:dice=1-1:wild=0"]


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else "corpus"
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if what == "cases":
        lower_priority()
        cases()
    elif what == "corpus":
        games = sorted(pd.read_csv(RESULTS / "sharpness.csv").game)
        if len(sys.argv) > 3:
            games = sys.argv[3:]
        run(games, jobs, "t04")
    elif what == "extra":
        run(EXTRA, jobs, "t04-extra")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
