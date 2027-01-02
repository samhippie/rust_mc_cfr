"""Topic T65: Hidden-Hand Odds at a Subgame Cut -- As-Dealt (D) vs Deduction (L) vs Rough-Policy Posterior (R).

Batch: Theory Batch 26 (topics/theory/batch-26/T65.md).
Closes Topic 81 Part 2.

Subcommands:
    select --mode trial|main     Screen and select fresh unsettled 4-stage duel games + exact NE + rough N.
    solve  --mode trial|main     Solve D, L, R (and secondaries L_sym, R*, unpulled D/L/R) and score full-game nash_conv.
    read   --mode trial|main     Print Topic 81 Part 2 gate, R1-R5 partition, paired t-CI O1-O4, and write results CSV/JSON.

Zero edits to any existing experiment file. All compute runs through th_slot.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
from scipy import stats

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import t70_core

ROOT = EXP_DIR.parent
RESULTS_DIR = ROOT / "results"
HOME = Path("F:/claude-hdd-scratch/theory/t65")
LAB_EXE = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t71/bin/lab-212e47f+turn.exe")
VIEWS_EXE = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t71/bin/t29_views-212e47f+turn.exe")
SOLVER_EXE = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t75/bin/t75_solve.exe")
UC_RULE = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"

BASE_PARAMS = "stages=4:actions=2:types=2:levels=5:see=1:draw=0:stay=0.2"
LEVELS = 5
TYPES = 2
ACTIONS = 2
START_LEVEL = 2
DEAL_PROB = 0.25

T_ROUGH_GRID = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128)
TAU_REL = 0.01
GAP_REL = 1e-6
EPS_FALLBACK = 1e-15
TINY = 1e-300
FLOOR = 1e-9

LOG = lambda x: np.log(np.maximum(x, TINY))  # noqa: E731


def game_name(seed: int) -> str:
    return f"duel:seed={seed}:{BASE_PARAMS}"


def next_levels_of(z: int) -> tuple[int, ...]:
    """Exact duel.rs chance_outcomes level ordering for stay=0.2, levels=5."""
    out: list[int] = []
    for nxt in (min(z + 1, LEVELS - 1), max(z - 1, 0), z):
        if nxt not in out:
            out.append(nxt)
    return tuple(out)


NEXT_LEVELS: dict[int, tuple[int, ...]] = {z: next_levels_of(z) for z in range(LEVELS)}


def _safe_run(cmd: list[str]) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return res.stdout


def export_tree(seed: int) -> Path:
    path = HOME / "trees" / f"duel-{seed}.tree"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        _safe_run([str(LAB_EXE), "export", game_name(seed), str(tmp)])
        tmp.replace(path)
    return path


def score_with_lab(tree_path: Path, strat_path: Path) -> float:
    lst = HOME / "tmp_score.txt"
    lst.parent.mkdir(parents=True, exist_ok=True)
    lst.write_text(f"{tree_path.as_posix()}\t{strat_path.as_posix()}\n", encoding="utf-8")
    out = _safe_run([str(SOLVER_EXE), "score", str(lst)])
    rows = list(csv.DictReader(ln for ln in out.splitlines() if ln and not ln.startswith("#")))
    return float(rows[0]["nash_conv"])


def solve_exact_ne(seed: int, tree_path: Path, span: float) -> tuple[np.ndarray, dict]:
    out_dir = HOME / "games" / str(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_f64 = out_dir / "exact-ne.f64"
    meta_json = out_dir / "exact-ne.json"
    if out_f64.exists() and meta_json.exists():
        return np.fromfile(out_f64, dtype="<f8"), json.loads(meta_json.read_text(encoding="utf-8"))
    lst = out_dir / "solve.list"
    stop_rel = float(GAP_REL)  # solver uses relative to tree range = span
    lst.write_text(f"{tree_path.as_posix()}\t{UC_RULE}\t20000\t{stop_rel!r}\t{out_f64.as_posix()}\n", encoding="utf-8")
    out = _safe_run([str(SOLVER_EXE), "solve", str(lst)])
    rows = list(csv.DictReader(ln for ln in out.splitlines() if ln and not ln.startswith("#")))
    row = {k: v for k, v in rows[0].items() if k != "out"}
    meta_json.write_text(json.dumps(row), encoding="utf-8")
    return np.fromfile(out_f64, dtype="<f8"), row


# ----------------------------------------------------------------------------
# Exact 4-stage duel tensor representation (parsed straight from exported .tree)
# ----------------------------------------------------------------------------


class Duel4:
    """Exact tensor representation of duel(stages=4, actions=2, types=2, levels=5, see=1, draw=0, stay=0.2).

    Verified in th65_tests.py to match lab-212e47f+turn.exe tree, t29_views, chance reaches,
    joint reaches, and nash_conv to <= 1e-12.
    """

    def __init__(self, tree_path: Path):
        rec, ch, pr, owner = t70_core.tree(tree_path)
        self.tree_path = tree_path
        self.kind = rec["k"].astype(int)
        self.edges = rec["e"].astype(int)
        self.info = np.where(self.kind >= 2, rec["i"], -1).astype(np.int64)
        self.value = rec["v"].astype(np.float64)
        self.child = ch.astype(int)
        self.chance = pr.astype(np.float64)
        self.owner = owner.astype(int)

        n = len(self.kind)
        self.first = np.cumsum(self.edges) - self.edges
        self.count = np.zeros(len(self.owner), int)
        at = self.kind >= 2
        self.count[self.info[at]] = self.edges[at]
        self.start = np.cumsum(self.count) - self.count
        self.slots = int(self.count.sum())
        assert np.all(self.count == ACTIONS)

        vals = self.value[self.kind == 0]
        self.span = float(vals.max() - vals.min())
        self.pay_level = np.array([2.0 * z / (LEVELS - 1) - 1.0 for z in range(LEVELS)], dtype=np.float64)

        # Build exact transition table trans[z, t0, t1, a0, a1, k] -> prob of NEXT_LEVELS[z][k]
        # and verify Markov identity across ALL 144 stage-2 public histories & all 4 stages!
        self.trans = {z: np.zeros((TYPES, TYPES, ACTIONS, ACTIONS, len(NEXT_LEVELS[z])), dtype=np.float64) for z in range(LEVELS)}
        seen_trans = {z: np.zeros((TYPES, TYPES, ACTIONS, ACTIONS), dtype=bool) for z in range(LEVELS)}

        # Map from infoset id -> exact (player, own_type, levels_tuple, own_acts, opp_acts)
        self.info_key: list[tuple] = [()] * len(self.owner)
        # Stage-indexed infoset ids for fast tensor <-> flat strategy conversion:
        # s1_info[p, t_p] = infoset id (stage 1)
        self.s1_info = np.full((2, TYPES), -1, dtype=int)
        # s2_info[p, t_p, a0_1, a1_1, k1] = infoset id (stage 2)
        n1 = len(NEXT_LEVELS[START_LEVEL])  # 3
        self.s2_info = np.full((2, TYPES, ACTIONS, ACTIONS, n1), -1, dtype=int)

        # Public stage-2 histories H_pub = (a0_1, a1_1, k1, a0_2, a1_2, k2) grouped by z2
        self.hpub_by_z2: dict[int, list[tuple[int, int, int, int, int, int, int]]] = {z: [] for z in range(LEVELS)}
        # s3_info[p, t_p, hpub_idx_flat] and s4_info
        self.all_hpub: list[tuple[int, int, int, int, int, int, int]] = []
        self.hpub_index: dict[tuple[int, int, int, int, int, int], int] = {}

        # Walk tree explicitly and verify structure + Markov property
        assert self.kind[0] == 1 and self.edges[0] == TYPES * TYPES
        self.deal = np.zeros((TYPES, TYPES), dtype=np.float64)

        # First pass: enumerate public histories in deterministic order
        for a0_1 in range(ACTIONS):
            for a1_1 in range(ACTIONS):
                for k1, z1 in enumerate(NEXT_LEVELS[START_LEVEL]):
                    for a0_2 in range(ACTIONS):
                        for a1_2 in range(ACTIONS):
                            for k2, z2 in enumerate(NEXT_LEVELS[z1]):
                                h = (a0_1, a1_1, k1, a0_2, a1_2, k2)
                                idx = len(self.all_hpub)
                                self.hpub_index[h] = idx
                                self.all_hpub.append((a0_1, a1_1, k1, a0_2, a1_2, k2, z2))
                                self.hpub_by_z2[z2].append((a0_1, a1_1, k1, a0_2, a1_2, k2, idx))

        n_hpub = len(self.all_hpub)
        assert n_hpub == 144
        assert [len(self.hpub_by_z2[z]) for z in range(LEVELS)] == [16, 32, 48, 32, 16]

        self.s3_info = np.full((2, TYPES, n_hpub), -1, dtype=int)
        self.s4_info = {
            z: np.full((2, TYPES, len(self.hpub_by_z2[z]), ACTIONS, ACTIONS, len(NEXT_LEVELS[z])), -1, dtype=int)
            for z in range(LEVELS)
        }
        self.hpub_pos_in_z2 = np.full(n_hpub, -1, dtype=int)
        self.hpub_z2 = np.array([h[6] for h in self.all_hpub], dtype=int)
        for z in range(LEVELS):
            for pos, (*_, idx) in enumerate(self.hpub_by_z2[z]):
                self.hpub_pos_in_z2[idx] = pos

        # Precompute exact stage-2 chance & action indices for each H_pub
        # For each z2, arrays of shape (B,): a0_1, a1_1, k1, a0_2, a1_2, k2, z1, hpub_idx
        self.group_meta: dict[int, dict[str, np.ndarray]] = {}
        for z in range(LEVELS):
            rows = self.hpub_by_z2[z]
            self.group_meta[z] = {
                "a0_1": np.array([r[0] for r in rows], dtype=int),
                "a1_1": np.array([r[1] for r in rows], dtype=int),
                "k1": np.array([r[2] for r in rows], dtype=int),
                "z1": np.array([NEXT_LEVELS[START_LEVEL][r[2]] for r in rows], dtype=int),
                "a0_2": np.array([r[3] for r in rows], dtype=int),
                "a1_2": np.array([r[4] for r in rows], dtype=int),
                "k2": np.array([r[5] for r in rows], dtype=int),
                "idx": np.array([r[6] for r in rows], dtype=int),
            }

        # Walk full exported tree, check exact Markov identity & fill infoset mappings
        self._markov_ok = True
        for d in range(TYPES * TYPES):
            t0, t1 = divmod(d, TYPES)
            e0 = d
            self.deal[t0, t1] = self.chance[e0]
            n_s1 = int(self.child[e0])
            self._walk_stage(n_s1, 0, t0, t1, START_LEVEL, (), (), (), seen_trans)
        assert np.allclose(self.deal, DEAL_PROB, atol=1e-14)
        for z in range(LEVELS):
            assert seen_trans[z].all(), f"Missing transition at level {z}"
            assert np.allclose(self.trans[z].sum(axis=-1), 1.0, atol=1e-14)

        # Recover exact `edge` from level=2, (a0,a1)=(0,0), (t0,t1)=(1,0) vs (0,1)
        p10 = self.trans[2][1, 0, 0, 0, 0] / (self.trans[2][1, 0, 0, 0, 0] + self.trans[2][1, 0, 0, 0, 1])
        p01 = self.trans[2][0, 1, 0, 0, 0] / (self.trans[2][0, 1, 0, 0, 0] + self.trans[2][0, 1, 0, 0, 1])
        self.edge = float(0.5 * (math.log(p10 / (1.0 - p10)) - math.log(p01 / (1.0 - p01))))

        # Precompute exact expected payoffs for each 2-stage second half from level z2
        # V_second[z2] has shape (TYPES, TYPES, ACTIONS, ACTIONS, len(NEXT_LEVELS[z2]), ACTIONS, ACTIONS)
        # representing expected payoff to player 0 after stage 4.
        self.V_second: dict[int, np.ndarray] = {}
        for z2 in range(LEVELS):
            nk3 = len(NEXT_LEVELS[z2])
            v2 = np.zeros((TYPES, TYPES, ACTIONS, ACTIONS, nk3, ACTIONS, ACTIONS), dtype=np.float64)
            for k3, z3 in enumerate(NEXT_LEVELS[z2]):
                ev4 = np.einsum("ijabk,k->ijab", self.trans[z3], self.pay_level[list(NEXT_LEVELS[z3])])
                v2[:, :, :, :, k3, :, :] = ev4[:, :, None, None, :, :]
            self.V_second[z2] = v2

        # Precompute P_chance_hpub[hpub_idx, t0, t1]
        self.P_chance_hpub = np.zeros((n_hpub, TYPES, TYPES), dtype=np.float64)
        for idx, (a0_1, a1_1, k1, a0_2, a1_2, k2, z2) in enumerate(self.all_hpub):
            z1 = NEXT_LEVELS[START_LEVEL][k1]
            self.P_chance_hpub[idx] = self.trans[START_LEVEL][:, :, a0_1, a1_1, k1] * self.trans[z1][:, :, a0_2, a1_2, k2]

        # Precompute exact node-level full-tree arrays for exact fast CFR+ and nash_conv
        # Stage 1 chance: C1[t0, t1, a0_1, a1_1, k1]
        self.C1 = self.trans[START_LEVEL]  # (2,2,2,2,3)
        # Stage 2 chance: C2[k1, t0, t1, a0_2, a1_2, k2]
        self.C2 = np.stack([self.trans[z1] for z1 in NEXT_LEVELS[START_LEVEL]], axis=0)  # (3,2,2,2,2,3)
        # Stage 3 chance & expected stage-4 payoff indexed by (k1, k2)
        self.EV_by_hpub = np.zeros((n_hpub, TYPES, TYPES), dtype=np.float64)  # unused placeholder

        # Precompute flat-array mapping for each player's strategy <-> structured tensors
        assert (self.s1_info >= 0).all()
        assert (self.s2_info >= 0).all()
        assert (self.s3_info >= 0).all()
        for z in range(LEVELS):
            assert (self.s4_info[z] >= 0).all()

        # Precompute tree edges for fast fallback/parity nash_conv
        self._build_fast_eval_cache()

    def _walk_stage(self, node: int, st: int, t0: int, t1: int, level: int, levels: tuple[int, ...], a0s: tuple[int, ...], a1s: tuple[int, ...], seen_trans: dict):
        if st == 4:
            assert self.kind[node] == 0
            expected_v = self.pay_level[level]
            assert abs(self.value[node] - expected_v) < 1e-12
            return
        assert self.kind[node] == 2 and self.edges[node] == ACTIONS
        i0 = int(self.info[node])
        k0 = (0, t0, levels, a0s, a1s)
        self.info_key[i0] = k0

        if st == 0:
            self.s1_info[0, t0] = i0
        elif st == 1:
            self.s2_info[0, t0, a0s[0], a1s[0], NEXT_LEVELS[START_LEVEL].index(levels[0])] = i0
        elif st == 2:
            h = (a0s[0], a1s[0], NEXT_LEVELS[START_LEVEL].index(levels[0]), a0s[1], a1s[1], NEXT_LEVELS[levels[0]].index(levels[1]))
            self.s3_info[0, t0, self.hpub_index[h]] = i0
        elif st == 3:
            z1, z2 = levels[1], levels[2]
            z1_prev = levels[0]
            h = (a0s[0], a1s[0], NEXT_LEVELS[START_LEVEL].index(z1_prev), a0s[1], a1s[1], NEXT_LEVELS[z1_prev].index(z1))
            idx = self.hpub_index[h]
            pos = self.hpub_pos_in_z2[idx]
            k3 = NEXT_LEVELS[z1].index(z2)
            self.s4_info[z1][0, t0, pos, a0s[2], a1s[2], k3] = i0

        for a0 in range(ACTIONS):
            e1 = int(self.first[node] + a0)
            m = int(self.child[e1])
            assert self.kind[m] == 3 and self.edges[m] == ACTIONS
            i1 = int(self.info[m])
            k1 = (1, t1, levels, a1s, a0s)
            self.info_key[i1] = k1

            if st == 0:
                self.s1_info[1, t1] = i1
            elif st == 1:
                self.s2_info[1, t1, a0s[0], a1s[0], NEXT_LEVELS[START_LEVEL].index(levels[0])] = i1
            elif st == 2:
                h = (a0s[0], a1s[0], NEXT_LEVELS[START_LEVEL].index(levels[0]), a0s[1], a1s[1], NEXT_LEVELS[levels[0]].index(levels[1]))
                self.s3_info[1, t1, self.hpub_index[h]] = i1
            elif st == 3:
                z1, z2 = levels[1], levels[2]
                z1_prev = levels[0]
                h = (a0s[0], a1s[0], NEXT_LEVELS[START_LEVEL].index(z1_prev), a0s[1], a1s[1], NEXT_LEVELS[z1_prev].index(z1))
                idx = self.hpub_index[h]
                pos = self.hpub_pos_in_z2[idx]
                k3 = NEXT_LEVELS[z1].index(z2)
                self.s4_info[z1][1, t1, pos, a0s[2], a1s[2], k3] = i1

            for a1 in range(ACTIONS):
                e2 = int(self.first[m] + a1)
                c = int(self.child[e2])
                nxt_lvls = NEXT_LEVELS[level]
                assert self.kind[c] == 1 and self.edges[c] == len(nxt_lvls)
                probs = self.chance[self.first[c] : self.first[c] + self.edges[c]]
                if seen_trans[level][t0, t1, a0, a1]:
                    if not np.allclose(probs, self.trans[level][t0, t1, a0, a1], atol=0.0, rtol=0.0):
                        self._markov_ok = False
                        raise RuntimeError(f"Markov identity failed at level {level}, t=({t0},{t1}), a=({a0},{a1})")
                else:
                    self.trans[level][t0, t1, a0, a1] = probs
                    seen_trans[level][t0, t1, a0, a1] = True
                for k, z_nxt in enumerate(nxt_lvls):
                    gc = int(self.child[self.first[c] + k])
                    self._walk_stage(gc, st + 1, t0, t1, z_nxt, (*levels, z_nxt), (*a0s, a0), (*a1s, a1), seen_trans)

    def _build_fast_eval_cache(self):
        # Verify exact sequence-form backward induction structure in flat .tree arrays
        n = len(self.kind)
        m = len(self.child)
        self.up = np.repeat(np.arange(n), self.edges)
        self.nth = np.arange(m) - self.first[self.up]
        self.slot = np.where(self.kind[self.up] >= 2, self.start[np.where(self.kind[self.up] >= 2, self.info[self.up], 0)] + self.nth, -1)
        self.place = np.repeat(np.arange(len(self.owner)), self.count)

        # Build depth-wise edge steps
        steps = []
        before = np.array([0], dtype=int)
        while len(before):
            k = self.edges[before]
            e = np.repeat(self.first[before] - (np.cumsum(k) - k), k) + np.arange(k.sum())
            if not len(e):
                break
            steps.append(e)
            before = self.child[e]
        self.steps = steps

        # Last slot per player and chance reach per node
        last = np.full((n, 2), -1, dtype=int)
        luck = np.ones(n, dtype=np.float64)
        for e in steps:
            c, u = self.child[e], self.up[e]
            last[c] = last[u]
            for p in (0, 1):
                mine = self.kind[u] == 2 + p
                last[c[mine], p] = self.slot[e[mine]]
            luck[c] = luck[u] * np.where(self.kind[u] == 1, self.chance[e], 1.0)

        ends = np.flatnonzero(self.kind == 0)
        self.worth = luck[ends] * self.value[ends]
        self.ends = last[ends]

        # Parent slot per infoset & topological rank
        at = np.flatnonzero(self.kind >= 2)
        before_slot = np.full(len(self.owner), -9, dtype=int)
        before_slot[self.info[at]] = last[at, self.kind[at] - 2]
        assert (before_slot != -9).all()
        self.before_slot = before_slot
        rank = np.zeros(len(self.owner), dtype=int)
        for i in range(len(self.owner)):
            j, k = int(before_slot[i]), 0
            while j >= 0:
                j, k = int(before_slot[self.place[j]]), k + 1
            rank[i] = k
        self.rank = rank
        self.max_rank = int(rank.max())

        # Precompute rank slices for fast nash_conv
        self.rank_slots_p = {}
        self.rank_infos_p = {}
        for p in (0, 1):
            for k in range(self.max_rank + 1):
                self.rank_slots_p[(p, k)] = np.flatnonzero((self.rank == k)[self.place] & (self.owner[self.place] == p))
                self.rank_infos_p[(p, k)] = np.flatnonzero((self.rank == k) & (self.owner == p))

    def unpack_strat(self, x: np.ndarray) -> dict:
        """Unpack flat (slots,) strategy into structured stage tensors (actions last)."""
        p2 = x.reshape(len(self.owner), ACTIONS)
        s1 = [p2[self.s1_info[p]] for p in (0, 1)]  # (2,2)
        s2 = [p2[self.s2_info[p]] for p in (0, 1)]  # (2,2,2,3,2)
        s3 = [p2[self.s3_info[p]] for p in (0, 1)]  # (2,144,2)
        s4 = [{z: p2[self.s4_info[z][p]] for z in range(LEVELS)} for p in (0, 1)]  # (2,B,2,2,nk3,2)
        return {"s1": s1, "s2": s2, "s3": s3, "s4": s4}

    def pack_strat(self, s1: list, s2: list, s3: list, s4: list) -> np.ndarray:
        """Pack structured stage tensors back into flat (slots,) strategy."""
        p2 = np.zeros((len(self.owner), ACTIONS), dtype=np.float64)
        for p in (0, 1):
            p2[self.s1_info[p]] = s1[p]
            p2[self.s2_info[p]] = s2[p]
            p2[self.s3_info[p]] = s3[p]
            for z in range(LEVELS):
                p2[self.s4_info[z][p]] = s4[p][z]
        assert np.allclose(p2.sum(axis=1), 1.0, atol=1e-12)
        return p2.reshape(-1)

    def even_strat(self) -> np.ndarray:
        return np.full(self.slots, 1.0 / ACTIONS, dtype=np.float64)

    def nash_conv(self, x: np.ndarray) -> float:
        """Exact full-game nash_conv in float64 via sequence form (matches lab Evaluator to <= 1e-12)."""
        plan = []
        for p in (0, 1):
            r = np.ones(self.slots + 1, dtype=np.float64)
            for k in range(self.max_rank + 1):
                j = self.rank_slots_p[(p, k)]
                r[j] = r[self.before_slot[self.place[j]]] * x[j]
            plan.append(r)
        total = 0.0
        n_infos = len(self.owner)
        for p in (0, 1):
            a, b = self.ends[:, p], self.ends[:, 1 - p]
            u = np.bincount(a + 1, (1 - 2 * p) * self.worth * plan[1 - p][b], minlength=self.slots + 1)
            for k in range(self.max_rank, -1, -1):
                i = self.rank_infos_p[(p, k)]
                if len(i):
                    top = np.full(n_infos, -np.inf, dtype=np.float64)
                    j = self.rank_slots_p[(p, k)]
                    np.maximum.at(top, self.place[j], u[j + 1])
                    np.add.at(u, self.before_slot[i] + 1, top[i])
            total += u[0]
        return float(total)

    def full_reach_prob(self, strat_x: np.ndarray, hpub_idx: int) -> np.ndarray:
        """Exact full-game root-to-H_pub joint reach P_deal * P_chance * P_x0 * P_x1 for each (t0, t1)."""
        st = self.unpack_strat(strat_x)
        a0_1, a1_1, k1, a0_2, a1_2, k2, _ = self.all_hpub[hpub_idx]
        p0 = st["s1"][0][:, a0_1] * st["s2"][0][:, a0_1, a1_1, k1, a0_2]  # (2,)
        p1 = st["s1"][1][:, a1_1] * st["s2"][1][:, a0_1, a1_1, k1, a1_2]  # (2,)
        return self.deal * self.P_chance_hpub[hpub_idx] * p0[:, None] * p1[None, :]

    def stage12_tv_max(self, strat_x: np.ndarray) -> float:
        """max_{p, t != t'} TV(pi_p(t), pi_p(t')) over stage 1-2 infosets."""
        st = self.unpack_strat(strat_x)
        best = 0.0
        for p in (0, 1):
            # Stage 1
            best = max(best, float(0.5 * np.abs(st["s1"][p][0] - st["s1"][p][1]).sum()))
            # Stage 2
            tv2 = 0.5 * np.abs(st["s2"][p][0] - st["s2"][p][1]).sum(axis=-1)
            best = max(best, float(tv2.max()))
        return best

    def cfr_plus_rough(self, n_passes: int = 1000) -> tuple[np.ndarray, float, int, dict[int, float]]:
        """Plain tabular alternating CFR+ from uniform at t=0.

        Uniformly-weighted average strategy N_t = (1/(t+1)) * (sigma_0 + sum_{k=1}^t sigma_k)
        guaranteeing N_t(a) >= 1/(2*(t+1)) > 0 everywhere (Critic M3 fix).
        Returns (N_best, nc_last_1000, t_rough, nc_by_t).
        """
        n_infos = len(self.owner)
        reg = np.zeros((n_infos, ACTIONS), dtype=np.float64)
        cur = np.full((n_infos, ACTIONS), 0.5, dtype=np.float64)
        avg_sum = cur.copy()  # includes sigma_0 = uniform!

        # Precompute flattened terminal info arrays for fast exact CFR+
        # We compute reach/value in sequence form by rank
        saved_N: dict[int, np.ndarray] = {}
        t_set = set(T_ROUGH_GRID)

        for t in range(1, n_passes + 1):
            for p in (0, 1):
                x = cur.reshape(-1)
                # Opponent sequence reach
                opp = 1 - p
                r_opp = np.ones(self.slots + 1, dtype=np.float64)
                for k in range(self.max_rank + 1):
                    j = self.rank_slots_p[(opp, k)]
                    r_opp[j] = r_opp[self.before_slot[self.place[j]]] * x[j]

                a, b = self.ends[:, p], self.ends[:, opp]
                # Counterfactual value of each slot of player p (not divided by p's reach)
                u = np.bincount(a + 1, (1 - 2 * p) * self.worth * r_opp[b], minlength=self.slots + 1)
                for k in range(self.max_rank, -1, -1):
                    i = self.rank_infos_p[(p, k)]
                    if len(i):
                        j = self.rank_slots_p[(p, k)]
                        vals = u[j + 1].reshape(-1, ACTIONS)
                        idx_infos = self.place[j[::ACTIONS]]
                        strat_i = cur[idx_infos]
                        ev_i = (strat_i * vals).sum(axis=1)
                        np.add.at(u, self.before_slot[idx_infos] + 1, ev_i)
                        # Instantaneous regret + CFR+ floor at 0
                        reg[idx_infos] = np.maximum(0.0, reg[idx_infos] + (vals - ev_i[:, None]))

                # Update current strategy for player p immediately (alternating CFR+)
                p_infos = self.owner == p
                r_p = reg[p_infos]
                s_p = r_p.sum(axis=1, keepdims=True)
                cur[p_infos] = np.where(s_p > 0.0, r_p / np.maximum(s_p, TINY), 0.5)

            avg_sum += cur
            if t in t_set:
                saved_N[t] = (avg_sum / (t + 1)).reshape(-1).copy()

        nc_last_1000 = self.nash_conv(cur.reshape(-1))
        even_error = self.nash_conv(self.even_strat())
        nc_by_t = {t: self.nash_conv(saved_N[t]) for t in T_ROUGH_GRID}
        t_rough = min(T_ROUGH_GRID, key=lambda t: abs(nc_by_t[t] / even_error - 0.25))
        return saved_N[t_rough], nc_last_1000, t_rough, nc_by_t


# ----------------------------------------------------------------------------
# Batched 2-stage dilated-KL safe-opt-out saddle-point solver (Critic B3 & M5)
# ----------------------------------------------------------------------------


def _soft_from_logits(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=-1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(axis=-1, keepdims=True)


def _kl_div(p: np.ndarray, log_n: np.ndarray) -> np.ndarray:
    return (p * (LOG(p) - log_n)).sum(axis=-1)


def _left_opt_out(z: np.ndarray, go: np.ndarray, tau: float) -> np.ndarray:
    """Max gain of opponent opt-out z in (0, 1) against benchmark V_N (matching t81_core._left_out)."""
    m = np.maximum(go, 0.0)
    best = m + tau * np.log(0.5 * np.exp((go - m) / tau) + 0.5 * np.exp(-m / tau))
    have = z * go - tau * (z * LOG(2.0 * z) + (1.0 - z) * LOG(2.0 * (1.0 - z)))
    return best - have


def _dilated_kl_best_resp_gap(
    x1: np.ndarray,
    x2: np.ndarray,
    log_n1: np.ndarray,
    log_n2: np.ndarray,
    alpha1: np.ndarray,
    alpha2: np.ndarray,
    q2_num: np.ndarray,
    q1_pay_num: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Exact dilated-KL best-response gap per batch item b for a 2-stage player.

    Shapes:
      x1: (B, T, A), log_n1: (T, A)
      x2: (B, T, A, A, K, A), log_n2: (T, A, A, K, A)
      alpha1: (B, T) -- stage-1 reach weight
      alpha2: (B, T, A, A, K) -- conditional stage-2 reach weight (given stage-1 action a)
      q2_num: (B, T, A, A, K, A) -- numerator sum over t_q of P * z * y1 * (y2 . U)
      q1_pay_num: (B, T, A) -- sum over (b1, k) of sum_{a2} x2 * q2_num
    Returns:
      gap: (B,) max over t of (V_soft_best(t) - V_current(t))
    """
    # Conditional stage-2 Q-values divided by positive reach alpha1 * alpha2
    denom2 = np.maximum(alpha1[:, :, None, None, None] * alpha2, TINY)
    q2 = np.where((alpha1[:, :, None, None, None] * alpha2) > 0.0, q2_num / denom2, 0.0)[..., None]

    # Exact stage-2 soft best response value V2_soft(b, t, a1, b1, k)
    t2 = log_n2[None, ...] + q2 / tau
    m2 = t2.max(axis=-1)
    v2_soft = tau * (m2 + np.log(np.exp(t2 - m2[..., None]).sum(axis=-1)))  # (B, T, A, A, K)

    # Current stage-2 value minus dilated KL
    kl2 = _kl_div(x2, log_n2[None, ...])  # (B, T, A, A, K)
    v2_cur = ((x2 * q2).sum(axis=-1)) - tau * kl2

    # Integrate over (b1, k) weighted by alpha2 (which already lives inside alpha1 * alpha2)
    denom1 = np.maximum(alpha1, TINY)[:, :, None]
    w2 = alpha2  # (B, T, A, A, K)
    q1_best = (w2 * v2_soft).sum(axis=(-2, -1)) / denom1  # wait: alpha2 is already relative to alpha1
    # Check: sum_{b1,k} alpha1 * alpha2 * v2 = alpha1 * sum_{b1,k} alpha2 * v2
    # Wait: if alpha2 is unnormalized weight (alpha_raw = sum_{t_q} P * M1), then
    # alpha1 * q1_best = sum_{b1,k} alpha_raw * v2_soft  ==>  q1_best = sum(alpha_raw * v2_soft) / alpha1.
    # Below we pass alpha2 = alpha_raw / alpha1, so q1_best = sum(alpha2 * v2_soft).
    q1_best = (alpha2 * v2_soft).sum(axis=(-2, -1))
    q1_cur = (alpha2 * v2_cur).sum(axis=(-2, -1))

    # Stage-1 best response vs current
    t1 = log_n1[None, ...] + q1_best / tau
    m1 = t1.max(axis=-1)
    v1_best = tau * (m1 + np.log(np.exp(t1 - m1[..., None]).sum(axis=-1)))  # (B, T)
    kl1 = _kl_div(x1, log_n1[None, ...])  # (B, T)
    v1_cur = (x1 * q1_cur).sum(axis=-1) - tau * kl1

    diff = np.where(alpha1 > 0.0, v1_best - v1_cur, 0.0)
    return diff.max(axis=1)


def solve_2stage_dilated_kl_batch(
    U_p: np.ndarray,
    w_p: np.ndarray,
    C1_p: np.ndarray,
    N1: np.ndarray,
    N2: np.ndarray,
    M1: np.ndarray,
    M2: np.ndarray,
    tau: float,
    opt_out: bool = True,
    stop_gap: float = 1e-6,
    max_iters: int = 8000,
    look_every: int = 25,
) -> dict:
    """Vectorized batched 2-stage dilated-KL safe-opt-out saddle-point solver.

    Player p maximizes and opponent q minimizes. All tensors use player-p-first axes:
      U_p:  (B, Tp, Tq, Ap1, Aq1, K, Ap2, Aq2) payoff to p
      w_p:  (B, Tp, Tq) belief weights (nonnegative, normalized per b)
      C1_p: (Tp, Tq, Ap1, Aq1, K) stage-s1 chance probs
      N1:   (Tp, Ap1), N2: (Tp, Ap1, Aq1, K, Ap2) rough policy for p
      M1:   (Tq, Aq1), M2: (Tq, Ap1, Aq1, K, Aq2) rough policy for q
    """
    B, Tp, Tq, Ap1, Aq1, K, Ap2, Aq2 = U_p.shape

    # Joint prior * stage-s1 chance weight P[b, tp, tq, ap1, aq1, k]
    P = w_p[:, :, :, None, None, None] * C1_p[None, :, :, :, :, :]  # (B, Tp, Tq, Ap1, Aq1, K)

    # Fixed N-weighted reach weights for strictly convex-concave dilated KL
    # p's stage-1 reach alpha1_p[b, tp] = sum_{tq} w_p[b, tp, tq]
    alpha1_p = w_p.sum(axis=2)  # (B, Tp)
    # p's stage-2 raw reach = sum_{tq} P * M1[tq, aq1]; conditional alpha2_p = raw / alpha1_p
    raw2_p = np.einsum("bijabk,jb->iabk".replace("i", "t").replace("j", "u"), P, M1) if False else (P * M1[None, None, :, None, :, None]).sum(axis=2)  # (B, Tp, Ap1, Aq1, K)
    alpha2_p = raw2_p / np.maximum(alpha1_p[:, :, None, None, None], TINY)

    # q's stage-1 reach alpha1_q[b, tq] = sum_{tp} w_p[b, tp, tq]
    alpha1_q = w_p.sum(axis=1)  # (B, Tq)
    # q's stage-2 raw reach = sum_{tp} P * N1[tp, ap1]; conditional alpha2_q = raw / alpha1_q
    raw2_q = (P * N1[None, :, None, :, None, None]).sum(axis=1)  # (B, Tq, Ap1, Aq1, K)
    alpha2_q = raw2_q / np.maximum(alpha1_q[:, :, None, None, None], TINY)

    # Benchmark V_N for opponent q under (N, M) weighted by w_p (compared WITHOUT pull cost!)
    # v_n_num[b, tq] = sum_{tp, ap1, aq1, k, ap2, aq2} P * N1 * M1 * N2 * M2 * U_p
    nm2_u = (U_p * N2[None, :, None, :, :, :, :, None] * M2[None, None, :, :, :, :, None, :]).sum(axis=(-2, -1))
    v_n_num = (P * N1[None, :, None, :, None, None] * M1[None, None, :, None, :, None] * nm2_u).sum(axis=(1, 3, 4, 5))  # (B, Tq)
    V_N = v_n_num / np.maximum(alpha1_q, TINY)  # (B, Tq)

    # Log rough policies
    log_n1 = LOG(N1)
    log_n2 = LOG(N2)
    log_m1 = LOG(M1)
    log_m2 = LOG(M2)

    # Initialize logits at rough policy N, M and z = 0.5 (lz = 0)
    lx1 = np.broadcast_to(log_n1, (B, Tp, Ap1)).copy()
    lx2 = np.broadcast_to(log_n2, (B, Tp, Ap1, Aq1, K, Ap2)).copy()
    ly1 = np.broadcast_to(log_m1, (B, Tq, Aq1)).copy()
    ly2 = np.broadcast_to(log_m2, (B, Tq, Ap1, Aq1, K, Aq2)).copy()
    lz = np.zeros((B, Tq), dtype=np.float64)

    # Output buffers for per-batch-item early freezing once converged
    out_x1 = _soft_from_logits(lx1)
    out_x2 = _soft_from_logits(lx2)
    out_y1 = _soft_from_logits(ly1)
    out_y2 = _soft_from_logits(ly2)
    out_z = np.full((B, Tq), 0.5 if opt_out else 1.0, dtype=np.float64)

    active = np.arange(B)
    old = None
    step = 1.0
    best_gap = np.inf
    since = 0
    gaps = np.full(B, np.inf, dtype=np.float64)
    iters = np.zeros(B, dtype=int)

    # For unnormalized payoff projections:
    # We keep working tensors for all active items (B_act)
    b_idx = np.arange(B)
    for it in range(1, max_iters + 1):
        x1 = _soft_from_logits(lx1)
        x2 = _soft_from_logits(lx2)
        y1 = _soft_from_logits(ly1)
        y2 = _soft_from_logits(ly2)
        z = (1.0 / (1.0 + np.exp(-np.clip(lz, -700.0, 700.0)))) if opt_out else np.ones((B, Tq), dtype=np.float64)

        # Stage-2 expected payoffs given current x2, y2
        # u_y2[b, tp, tq, ap1, aq1, k, ap2] = sum_{aq2} y2 * U_p
        u_y2 = (U_p * y2[:, None, :, :, :, :, None, :]).sum(axis=-1)
        # u_x2y2[b, tp, tq, ap1, aq1, k] = sum_{ap2} x2 * u_y2
        u_x2y2 = (u_y2 * x2[:, :, None, :, :, :, :]).sum(axis=-1)

        # --- Player p gradients ---
        w_p_eff = P * z[:, None, :, None, None, None] * y1[:, None, :, None, :, None]  # (B, Tp, Tq, Ap1, Aq1, K)
        q2_p_num = (w_p_eff[..., None] * u_y2).sum(axis=2)  # (B, Tp, Ap1, Aq1, K, Ap2)
        q2_p = np.where(raw2_p[..., None] > 0.0, q2_p_num / np.maximum(raw2_p[..., None], TINY), 0.0)

        kl2_p = _kl_div(x2, log_n2[None, ...])
        q1_p = (alpha2_p * ((x2 * q2_p).sum(axis=-1) - tau * kl2_p)).sum(axis=(-2, -1))

        # --- Opponent q gradients (minimizes U_p, so maximizes -U_p) ---
        u_x2 = (U_p * x2[:, :, None, :, :, :, :, None]).sum(axis=-2)  # (B, Tp, Tq, Ap1, Aq1, K, Aq2)
        w_q_eff = P * z[:, None, :, None, None, None] * x1[:, :, None, :, None, None]
        q2_q_num = -(w_q_eff[..., None] * u_x2).sum(axis=1)  # (B, Tq, Ap1, Aq1, K, Aq2)
        q2_q = np.where(raw2_q[..., None] > 0.0, q2_q_num / np.maximum(raw2_q[..., None], TINY), 0.0)

        kl2_q = _kl_div(y2, log_m2[None, ...])
        q1_q = (alpha2_q * ((y2 * q2_q).sum(axis=-1) - tau * kl2_q)).sum(axis=(-2, -1))

        # --- Opt-out gradient for q ---
        if opt_out:
            # Going-on payoff to p for each tq: sum_{tp, ap1, aq1, k} P * x1 * y1 * u_x2y2 / alpha1_q
            v_go_num = (P * x1[:, :, None, :, None, None] * y1[:, None, :, None, :, None] * u_x2y2).sum(axis=(1, 3, 4, 5))
            v_go = v_go_num / np.maximum(alpha1_q, TINY)
            # q maximizes -(v_go - V_N) = V_N - v_go
            go_q = V_N - v_go
        else:
            go_q = np.zeros((B, Tq), dtype=np.float64)

        if it % look_every == 0 or it == max_iters:
            # Compute exact duality gap per batch item
            gap_p = _dilated_kl_best_resp_gap(x1, x2, log_n1, log_n2, alpha1_p, alpha2_p, q2_p_num, None, tau)
            gap_q = _dilated_kl_best_resp_gap(y1, y2, log_m1, log_m2, alpha1_q, alpha2_q, q2_q_num, None, tau)
            gap_z = _left_opt_out(z, go_q, tau).max(axis=1) if opt_out else np.zeros(B, dtype=np.float64)
            g_now = np.maximum(np.maximum(gap_p, gap_q), gap_z)
            max_g = float(g_now.max())
            if max_g <= stop_gap:
                gaps = g_now
                iters[:] = it
                out_x1, out_x2, out_y1, out_y2, out_z = x1, x2, y1, y2, z
                break
            if max_g < best_gap * 0.5:
                best_gap, since = max_g, it
            elif it - since >= 1500:
                step *= 0.5
                best_gap, since = max_g, it
            gaps = g_now
            iters[:] = it
            out_x1, out_x2, out_y1, out_y2, out_z = x1, x2, y1, y2, z

        # Optimistic mirror descent update with exact proximal KL pull (t81_core.py:302)
        if old is None:
            hx1, hx2, hy1, hy2, hz = q1_p, q2_p, q1_q, q2_q, go_q
        else:
            hx1 = 2.0 * q1_p - old[0]
            hx2 = 2.0 * q2_p - old[1]
            hy1 = 2.0 * q1_q - old[2]
            hy2 = 2.0 * q2_q - old[3]
            hz = 2.0 * go_q - old[4]
        old = (q1_p, q2_p, q1_q, q2_q, go_q)

        f = 1.0 / (1.0 + step * tau)
        lx1 = f * (lx1 + step * hx1 + step * tau * log_n1[None, ...])
        lx1 -= lx1.max(axis=-1, keepdims=True)
        lx2 = f * (lx2 + step * hx2 + step * tau * log_n2[None, ...])
        lx2 -= lx2.max(axis=-1, keepdims=True)
        ly1 = f * (ly1 + step * hy1 + step * tau * log_m1[None, ...])
        ly1 -= ly1.max(axis=-1, keepdims=True)
        ly2 = f * (ly2 + step * hy2 + step * tau * log_m2[None, ...])
        ly2 -= ly2.max(axis=-1, keepdims=True)
        if opt_out:
            lz = f * (lz + step * hz)

    # Exact expected payoff V(b, tp, tq) of solved pair (x1, x2, y1, y2) WITHOUT multiplying by z!
    u_xy2 = (U_p * out_x2[:, :, None, :, :, :, :, None] * out_y2[:, None, :, :, :, :, None, :]).sum(axis=(-2, -1))
    V_pair = (C1_p[None, ...] * out_x1[:, :, None, :, None, None] * out_y1[:, None, :, None, :, None] * u_xy2).sum(axis=(3, 4, 5))

    return {
        "x1": out_x1,
        "x2": out_x2,
        "y1": out_y1,
        "y2": out_y2,
        "z": out_z,
        "V_pair": V_pair,  # (B, Tp, Tq) payoff to p WITHOUT z
        "gaps": gaps,
        "iters": iters,
    }


def solve_2stage_unpulled_batch(
    U_p: np.ndarray,
    w_p: np.ndarray,
    C1_p: np.ndarray,
    stop_gap: float = 1e-6,
    max_iters: int = 8000,
    look_every: int = 50,
) -> dict:
    """Vectorized batched unpulled (tau=0, no opt-out) 2-stage zero-sum solver using alternating CFR+."""
    B, Tp, Tq, Ap1, Aq1, K, Ap2, Aq2 = U_p.shape
    P = w_p[:, :, :, None, None, None] * C1_p[None, :, :, :, :, :]  # (B, Tp, Tq, Ap1, Aq1, K)

    r1_p = np.zeros((B, Tp, Ap1), dtype=np.float64)
    r2_p = np.zeros((B, Tp, Ap1, Aq1, K, Ap2), dtype=np.float64)
    r1_q = np.zeros((B, Tq, Aq1), dtype=np.float64)
    r2_q = np.zeros((B, Tq, Ap1, Aq1, K, Aq2), dtype=np.float64)

    x1 = np.full((B, Tp, Ap1), 1.0 / Ap1, dtype=np.float64)
    x2 = np.full((B, Tp, Ap1, Aq1, K, Ap2), 1.0 / Ap2, dtype=np.float64)
    y1 = np.full((B, Tq, Aq1), 1.0 / Aq1, dtype=np.float64)
    y2 = np.full((B, Tq, Ap1, Aq1, K, Aq2), 1.0 / Aq2, dtype=np.float64)

    sx1 = np.zeros_like(x1)
    sx2 = np.zeros_like(x2)
    sy1 = np.zeros_like(y1)
    sy2 = np.zeros_like(y2)
    w_sum = 0.0

    gaps = np.full(B, np.inf, dtype=np.float64)
    iters = np.zeros(B, dtype=int)

    def avg_strats():
        inv = 1.0 / max(w_sum, TINY)
        ax1 = sx1 * inv
        ax2 = sx2 * inv
        ay1 = sy1 * inv
        ay2 = sy2 * inv
        ax1 = np.where(ax1.sum(axis=-1, keepdims=True) > 0, ax1 / np.maximum(ax1.sum(axis=-1, keepdims=True), TINY), 0.5)
        ax2 = np.where(ax2.sum(axis=-1, keepdims=True) > 0, ax2 / np.maximum(ax2.sum(axis=-1, keepdims=True), TINY), 0.5)
        ay1 = np.where(ay1.sum(axis=-1, keepdims=True) > 0, ay1 / np.maximum(ay1.sum(axis=-1, keepdims=True), TINY), 0.5)
        ay2 = np.where(ay2.sum(axis=-1, keepdims=True) > 0, ay2 / np.maximum(ay2.sum(axis=-1, keepdims=True), TINY), 0.5)
        return ax1, ax2, ay1, ay2

    def exact_gap(ax1, ax2, ay1, ay2):
        # Best response value for p against (ay1, ay2)
        u_y2 = (U_p * ay2[:, None, :, :, :, :, None, :]).sum(axis=-1)
        br2_p = u_y2.max(axis=-1)  # (B, Tp, Tq, Ap1, Aq1, K)
        # Wait: p chooses x2 knowing (tp, ap1, aq1, k), NOT tq!
        w_py = P * ay1[:, None, :, None, :, None]
        q2_p = (w_py[..., None] * u_y2).sum(axis=2)  # (B, Tp, Ap1, Aq1, K, Ap2)
        q1_p = q2_p.max(axis=-1).sum(axis=(-2, -1))  # (B, Tp, Ap1)
        br_p = q1_p.max(axis=-1).sum(axis=1)  # (B,)

        # Best response value for q against (ax1, ax2) (minimizes U_p, so maximizes -U_p)
        u_x2 = -(U_p * ax2[:, :, None, :, :, :, :, None]).sum(axis=-2)
        w_qx = P * ax1[:, :, None, :, None, None]
        q2_q = (w_qx[..., None] * u_x2).sum(axis=1)  # (B, Tq, Ap1, Aq1, K, Aq2)
        q1_q = q2_q.max(axis=-1).sum(axis=(-3, -1))  # (B, Tq, Aq1)
        br_q = q1_q.max(axis=-1).sum(axis=1)  # (B,)
        return br_p + br_q

    for it in range(1, max_iters + 1):
        # Update player p
        u_y2 = (U_p * y2[:, None, :, :, :, :, None, :]).sum(axis=-1)
        w_py = P * y1[:, None, :, None, :, None]
        q2_p = (w_py[..., None] * u_y2).sum(axis=2)
        v2_p = (x2 * q2_p).sum(axis=-1)
        r2_p = np.maximum(0.0, r2_p + (q2_p - v2_p[..., None]))
        q1_p = v2_p.sum(axis=(-2, -1))
        v1_p = (x1 * q1_p).sum(axis=-1)
        r1_p = np.maximum(0.0, r1_p + (q1_p - v1_p[..., None]))
        s1p = r1_p.sum(axis=-1, keepdims=True)
        x1 = np.where(s1p > 0, r1_p / np.maximum(s1p, TINY), 0.5)
        s2p = r2_p.sum(axis=-1, keepdims=True)
        x2 = np.where(s2p > 0, r2_p / np.maximum(s2p, TINY), 0.5)

        # Update opponent q
        u_x2 = -(U_p * x2[:, :, None, :, :, :, :, None]).sum(axis=-2)
        w_qx = P * x1[:, :, None, :, None, None]
        q2_q = (w_qx[..., None] * u_x2).sum(axis=1)
        v2_q = (y2 * q2_q).sum(axis=-1)
        r2_q = np.maximum(0.0, r2_q + (q2_q - v2_q[..., None]))
        q1_q = v2_q.sum(axis=(-3, -1))
        v1_q = (y1 * q1_q).sum(axis=-1)
        r1_q = np.maximum(0.0, r1_q + (q1_q - v1_q[..., None]))
        s1q = r1_q.sum(axis=-1, keepdims=True)
        y1 = np.where(s1q > 0, r1_q / np.maximum(s1q, TINY), 0.5)
        s2q = r2_q.sum(axis=-1, keepdims=True)
        y2 = np.where(s2q > 0, r2_q / np.maximum(s2q, TINY), 0.5)

        # Linearly weighted CFR+ average
        wt = float(it)
        sx1 += wt * x1
        sx2 += wt * x2
        sy1 += wt * y1
        sy2 += wt * y2
        w_sum += wt

        if it % look_every == 0 or it == max_iters:
            ax1, ax2, ay1, ay2 = avg_strats()
            g = exact_gap(ax1, ax2, ay1, ay2)
            gaps = g
            iters[:] = it
            if float(g.max()) <= stop_gap:
                break

    ax1, ax2, ay1, ay2 = avg_strats()
    u_xy2 = (U_p * ax2[:, :, None, :, :, :, :, None] * ay2[:, None, :, :, :, :, None, :]).sum(axis=(-2, -1))
    V_pair = (C1_p[None, ...] * ax1[:, :, None, :, None, None] * ay1[:, None, :, None, :, None] * u_xy2).sum(axis=(3, 4, 5))
    return {"x1": ax1, "x2": ax2, "y1": ay1, "y2": ay2, "z": np.ones((B, Tq)), "V_pair": V_pair, "gaps": gaps, "iters": iters}


# ----------------------------------------------------------------------------
# Belief construction & full subgame-cut solver for one arm
# ----------------------------------------------------------------------------


def build_beliefs(duel: Duel4, st_N: dict, st_star: dict | None, arm: str, p: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact (w_second, w_end) of shape (144, TYPES, TYPES) in (t0, t1) order for player p.

    Exact Critic B2 rules:
      D:      second = P_deal,                           end = P_deal
      L:      second = P_deal * P_chance * P_{N,p},      end = P_deal * P_chance
      R:      second = P_deal * P_chance * P_{N,p} * P_{N,-p}, end = P_deal * P_chance * P_{N,-p}
      L_sym:  second = P_deal * P_chance,                end = P_deal * P_chance
      R_star: second = P_deal * P_chance * P_{N,p} * P_{star,-p}, end = P_deal * P_chance * P_{star,-p}
    Fallbacks:
      if sum(w_L) < 1e-15 -> P_deal * P_chance
      if sum(w_R) < 1e-15 -> w_L (or w_L_end for end)
    """
    n_hpub = len(duel.all_hpub)
    p_deal = np.broadcast_to(duel.deal[None, :, :], (n_hpub, TYPES, TYPES)).copy()
    p_ch = p_deal * duel.P_chance_hpub

    def _norm(w: np.ndarray, fb: np.ndarray) -> np.ndarray:
        s = w.sum(axis=(1, 2), keepdims=True)
        out = np.where(s >= EPS_FALLBACK, w, fb)
        out = out / np.maximum(out.sum(axis=(1, 2), keepdims=True), TINY)
        return out

    if arm in ("D", "D_unpulled"):
        w = p_deal / p_deal.sum(axis=(1, 2), keepdims=True)
        return w, w

    if arm == "L_sym":
        w = _norm(p_ch, p_deal)
        return w, w

    # Compute P_{N,0}(t0) and P_{N,1}(t1) for all 144 H_pub
    p_n = [np.zeros((n_hpub, TYPES), dtype=np.float64), np.zeros((n_hpub, TYPES), dtype=np.float64)]
    p_s = [np.zeros((n_hpub, TYPES), dtype=np.float64), np.zeros((n_hpub, TYPES), dtype=np.float64)]
    for idx, (a0_1, a1_1, k1, a0_2, a1_2, k2, _) in enumerate(duel.all_hpub):
        p_n[0][idx] = st_N["s1"][0][:, a0_1] * st_N["s2"][0][:, a0_1, a1_1, k1, a0_2]
        p_n[1][idx] = st_N["s1"][1][:, a1_1] * st_N["s2"][1][:, a0_1, a1_1, k1, a1_2]
        if st_star is not None:
            p_s[0][idx] = st_star["s1"][0][:, a0_1] * st_star["s2"][0][:, a0_1, a1_1, k1, a0_2]
            p_s[1][idx] = st_star["s1"][1][:, a1_1] * st_star["s2"][1][:, a0_1, a1_1, k1, a1_2]

    q = 1 - p
    fac_p = p_n[p][:, :, None] if p == 0 else p_n[p][:, None, :]
    w_L_end = _norm(p_ch, p_deal)
    w_L_raw = p_ch * fac_p
    w_L = _norm(w_L_raw, w_L_end)

    if arm in ("L", "L_unpulled"):
        return w_L, w_L_end

    if arm in ("R", "R_unpulled"):
        fac_q = p_n[q][:, None, :] if q == 1 else p_n[q][:, :, None]
        w_r = _norm(w_L_raw * fac_q, w_L)
        return w_r, w_r

    if arm == "R_drop_p":
        fac_q = p_n[q][:, None, :] if q == 1 else p_n[q][:, :, None]
        return _norm(w_L_raw * fac_q, w_L), _norm(p_ch * fac_q, w_L_end)

    if arm == "R_star":
        assert st_star is not None
        fac_q = p_s[q][:, None, :] if q == 1 else p_s[q][:, :, None]
        w_rs = _norm(w_L_raw * fac_q, w_L)
        return w_rs, w_rs

    raise ValueError(f"Unknown arm: {arm}")


def _to_p_first_pay(U0: np.ndarray, p: int) -> np.ndarray:
    """Convert (..., t0, t1, a0_1, a1_1, k, a0_2, a1_2) P0 payoff to (..., tp, tq, ap1, aq1, k, ap2, aq2) Pp payoff."""
    if p == 0:
        return U0
    # Swap (t0, t1), (a0_1, a1_1), (a0_2, a1_2) and negate payoff
    return -np.swapaxes(np.swapaxes(np.swapaxes(U0, -7, -6), -5, -4), -2, -1)


def _to_p_first_c1(C1: np.ndarray, p: int) -> np.ndarray:
    """Convert (t0, t1, a0_1, a1_1, k) to (tp, tq, ap1, aq1, k)."""
    if p == 0:
        return C1
    return np.swapaxes(np.swapaxes(C1, 0, 1), 2, 3)


def _to_p_first_w(w: np.ndarray, p: int) -> np.ndarray:
    """Convert (B, t0, t1) to (B, tp, tq)."""
    return w if p == 0 else np.swapaxes(w, 1, 2)


def _to_p_first_s2(s2_arr: np.ndarray, p: int) -> np.ndarray:
    """Convert (t_own, a0_1, a1_1, k, a_own2) to (t_own, ap1, aq1, k, a_own2)."""
    return s2_arr if p == 0 else np.swapaxes(s2_arr, 1, 2)


def _from_p_first_s2(s2_p: np.ndarray, p: int) -> np.ndarray:
    """Convert (..., t_own, ap1, aq1, k, a_own2) back to (..., t_own, a0_1, a1_1, k, a_own2)."""
    return s2_p if p == 0 else np.swapaxes(s2_p, -4, -3)


def _to_p_first_s4(s4_arr: np.ndarray, p: int) -> np.ndarray:
    """Convert (t_own, B, a0_3, a1_3, k3, a_own4) -> (B, t_own, ap3, aq3, k3, a_own4)."""
    arr = np.moveaxis(s4_arr, 1, 0)  # (B, t_own, a0_3, a1_3, k3, a_own4)
    return arr if p == 0 else np.swapaxes(arr, 2, 3)


def _from_p_first_s4(s4_p: np.ndarray, p: int) -> np.ndarray:
    """Convert (B, t_own, ap3, aq3, k3, a_own4) -> (t_own, B, a0_3, a1_3, k3, a_own4)."""
    arr = s4_p if p == 0 else np.swapaxes(s4_p, 2, 3)
    return np.moveaxis(arr, 0, 1)


def solve_arm(
    duel: Duel4,
    N_flat: np.ndarray,
    star_flat: np.ndarray | None,
    arm: str,
    tau_rel: float = TAU_REL,
    gap_rel: float = GAP_REL,
    max_iters: int = 8000,
) -> dict:
    """Solve full 4-stage subgame-cut strategy pi^arm for one arm and evaluate exact full-game nash_conv."""
    t0_wall = time.perf_counter()
    st_N = duel.unpack_strat(N_flat)
    st_star = duel.unpack_strat(star_flat) if star_flat is not None else None
    unpulled = arm.endswith("_unpulled")
    tau = 0.0 if unpulled else tau_rel * duel.span
    stop_gap = gap_rel * duel.span
    opt_out = not unpulled

    out_s1 = [None, None]
    out_s2 = [None, None]
    out_s3 = [np.zeros((TYPES, len(duel.all_hpub), ACTIONS), dtype=np.float64) for _ in range(2)]
    out_s4 = [{z: np.zeros((TYPES, len(duel.hpub_by_z2[z]), ACTIONS, ACTIONS, len(NEXT_LEVELS[z]), ACTIONS), dtype=np.float64) for z in range(LEVELS)} for _ in range(2)]

    all_gaps: list[float] = []
    n_missed = 0
    max_gap = 0.0

    for p in (0, 1):
        q = 1 - p
        w_sec, w_end = build_beliefs(duel, st_N, st_star, arm, p)
        same_weights = np.allclose(w_sec, w_end, atol=0.0, rtol=0.0)

        # Build first-half expected end payoff table V_end[t0, t1, a0_1, a1_1, k1, a0_2, a1_2] (to P0)
        V_end0 = np.zeros((TYPES, TYPES, ACTIONS, ACTIONS, len(NEXT_LEVELS[START_LEVEL]), ACTIONS, ACTIONS), dtype=np.float64)

        for z2 in range(LEVELS):
            meta = duel.group_meta[z2]
            idxs = meta["idx"]
            B = len(idxs)
            U_p = _to_p_first_pay(np.broadcast_to(duel.V_second[z2][None, ...], (B, *duel.V_second[z2].shape)), p)
            C1_p = _to_p_first_c1(duel.trans[z2], p)

            # Rough policy for this second-half group (averaged across H_pub? NO — per H_pub!)
            # Actually, N_flat has its own s3[p][:, idx] and s4[p][z2][:, pos].
            # Since solve_2stage_dilated_kl_batch uses shared (N1, N2), we call it per-H_pub or pass batched N!
            # Wait: check if N varies across H_pub in the same z2. Yes, N from CFR+ varies across H_pub!
            # So let's use a helper wrapper that handles per-b N1, N2, M1, M2 cleanly via broadcast.
            N1_b = np.moveaxis(st_N["s3"][p][:, idxs, :], 1, 0)  # (B, Tp, Ap1)
            M1_b = np.moveaxis(st_N["s3"][q][:, idxs, :], 1, 0)  # (B, Tq, Aq1)
            N2_b = _to_p_first_s4(st_N["s4"][p][z2], p)  # (B, Tp, Ap1, Aq1, K, Ap2)
            M2_b = _to_p_first_s4(st_N["s4"][q][z2], p)  # (B, Tq, Ap1, Aq1, K, Aq2)

            w_sec_b = _to_p_first_w(w_sec[idxs], p)
            w_end_b = _to_p_first_w(w_end[idxs], p)

            res_sec = _solve_2stage_batched_N(U_p, w_sec_b, C1_p, N1_b, N2_b, M1_b, M2_b, tau, opt_out, stop_gap, max_iters)
            g_sec = res_sec["gaps"]
            all_gaps.extend(g_sec.tolist())
            n_missed += int((g_sec > stop_gap).sum())
            max_gap = max(max_gap, float(g_sec.max()))

            # Store player p's second-half policy
            out_s3[p][:, idxs, :] = np.moveaxis(res_sec["x1"], 0, 1)
            out_s4[p][z2] = _from_p_first_s4(res_sec["x2"], p)

            # End-value solve (own past moves NOT counted)
            if same_weights:
                V_pair_p = res_sec["V_pair"]
            else:
                res_end = _solve_2stage_batched_N(U_p, w_end_b, C1_p, N1_b, N2_b, M1_b, M2_b, tau, opt_out, stop_gap, max_iters)
                g_end = res_end["gaps"]
                all_gaps.extend(g_end.tolist())
                n_missed += int((g_end > stop_gap).sum())
                max_gap = max(max_gap, float(g_end.max()))
                V_pair_p = res_end["V_pair"]

            # Convert V_pair_p (B, Tp, Tq) back to P0 payoff (B, t0, t1)
            V_pair_0 = V_pair_p if p == 0 else -np.swapaxes(V_pair_p, 1, 2)
            # Accumulate into V_end0 weighted by P(z2 | z1, a0_2, a1_2, t0, t1)
            a0_1, a1_1, k1, z1, a0_2, a1_2, k2 = (meta["a0_1"], meta["a1_1"], meta["k1"], meta["z1"], meta["a0_2"], meta["a1_2"], meta["k2"])
            for b in range(B):
                prob_z2 = duel.trans[int(z1[b])][:, :, int(a0_2[b]), int(a1_2[b]), int(k2[b])]
                V_end0[:, :, int(a0_1[b]), int(a1_1[b]), int(k1[b]), int(a0_2[b]), int(a1_2[b])] += prob_z2 * V_pair_0[b]

        # Solve 2-stage first half (B = 1) with root prior P_deal
        U1_p = _to_p_first_pay(V_end0[None, ...], p)
        C1_first = _to_p_first_c1(duel.trans[START_LEVEL], p)
        w1_p = _to_p_first_w(duel.deal[None, :, :], p)
        N1_f = st_N["s1"][p][None, ...]
        M1_f = st_N["s1"][q][None, ...]
        N2_f = _to_p_first_s2(st_N["s2"][p], p)[None, ...]
        M2_f = _to_p_first_s2(st_N["s2"][q], p)[None, ...]

        res_first = _solve_2stage_batched_N(U1_p, w1_p, C1_first, N1_f, N2_f, M1_f, M2_f, tau, opt_out, stop_gap, max_iters)
        g_f = float(res_first["gaps"][0])
        all_gaps.append(g_f)
        if g_f > stop_gap:
            n_missed += 1
        max_gap = max(max_gap, g_f)

        out_s1[p] = res_first["x1"][0]
        out_s2[p] = _from_p_first_s2(res_first["x2"][0], p)

    strat = duel.pack_strat(out_s1, out_s2, out_s3, out_s4)
    nc = duel.nash_conv(strat)
    out = {
        "arm": arm,
        "nc": nc,
        "n_subgames": len(all_gaps),
        "n_missed_gap": n_missed,
        "max_gap": max_gap,
        "max_gap_rel": max_gap / duel.span,
        "wall_s": time.perf_counter() - t0_wall,
        "strat": strat,
    }
    if star_flat is not None:
        st_out = duel.unpack_strat(strat)
        first_fixed = duel.pack_strat(st_star["s1"], st_star["s2"], st_out["s3"], st_out["s4"])
        second_fixed = duel.pack_strat(st_out["s1"], st_out["s2"], st_star["s3"], st_star["s4"])
        out["error_first_fixed"] = duel.nash_conv(first_fixed)
        out["error_second_fixed"] = duel.nash_conv(second_fixed)
    return out


def _solve_2stage_batched_N(
    U_p: np.ndarray,
    w_p: np.ndarray,
    C1_p: np.ndarray,
    N1: np.ndarray,
    N2: np.ndarray,
    M1: np.ndarray,
    M2: np.ndarray,
    tau: float,
    opt_out: bool,
    stop_gap: float,
    max_iters: int,
) -> dict:
    """Same exact solver as solve_2stage_dilated_kl_batch, supporting per-batch-item (N1, N2, M1, M2)."""
    if tau == 0.0 and not opt_out:
        return solve_2stage_unpulled_batch(U_p, w_p, C1_p, stop_gap=stop_gap, max_iters=max_iters)

    B, Tp, Tq, Ap1, Aq1, K, Ap2, Aq2 = U_p.shape
    P = w_p[:, :, :, None, None, None] * C1_p[None, :, :, :, :, :]

    alpha1_p = w_p.sum(axis=2)  # (B, Tp)
    raw2_p = (P * M1[:, None, :, None, :, None]).sum(axis=2)  # (B, Tp, Ap1, Aq1, K)
    alpha2_p = raw2_p / np.maximum(alpha1_p[:, :, None, None, None], TINY)

    alpha1_q = w_p.sum(axis=1)  # (B, Tq)
    raw2_q = (P * N1[:, :, None, :, None, None]).sum(axis=1)  # (B, Tq, Ap1, Aq1, K)
    alpha2_q = raw2_q / np.maximum(alpha1_q[:, :, None, None, None], TINY)

    nm2_u = (U_p * N2[:, :, None, :, :, :, :, None] * M2[:, None, :, :, :, :, None, :]).sum(axis=(-2, -1))
    v_n_num = (P * N1[:, :, None, :, None, None] * M1[:, None, :, None, :, None] * nm2_u).sum(axis=(1, 3, 4, 5))
    V_N = v_n_num / np.maximum(alpha1_q, TINY)

    log_n1 = LOG(N1)
    log_n2 = LOG(N2)
    log_m1 = LOG(M1)
    log_m2 = LOG(M2)

    lx1 = log_n1.copy()
    lx2 = log_n2.copy()
    ly1 = log_m1.copy()
    ly2 = log_m2.copy()
    lz = np.zeros((B, Tq), dtype=np.float64)

    out_x1 = _soft_from_logits(lx1)
    out_x2 = _soft_from_logits(lx2)
    out_y1 = _soft_from_logits(ly1)
    out_y2 = _soft_from_logits(ly2)
    out_z = np.full((B, Tq), 0.5 if opt_out else 1.0, dtype=np.float64)

    old = None
    step = 1.0
    best_gap = np.inf
    since = 0
    gaps = np.full(B, np.inf, dtype=np.float64)
    iters = np.zeros(B, dtype=int)
    look_every = 25

    def _gap_player(x1, x2, ln1, ln2, a1, a2, q2_num):
        denom2 = np.maximum(a1[:, :, None, None, None] * a2, TINY)
        q2 = np.where((a1[:, :, None, None, None] * a2) > 0.0, q2_num / denom2, 0.0)
        # Note q2_num has action axis last: (B, T, Ap1, Aq1, K, A_own2)
        t2 = ln2 + q2 / tau
        m2 = t2.max(axis=-1)
        v2_soft = tau * (m2 + np.log(np.exp(t2 - m2[..., None]).sum(axis=-1)))
        kl2 = (x2 * (LOG(x2) - ln2)).sum(axis=-1)
        v2_cur = (x2 * q2).sum(axis=-1) - tau * kl2
        return (a2 * v2_soft).sum(axis=(-2, -1)), (a2 * v2_cur).sum(axis=(-2, -1))

    for it in range(1, max_iters + 1):
        x1 = _soft_from_logits(lx1)
        x2 = _soft_from_logits(lx2)
        y1 = _soft_from_logits(ly1)
        y2 = _soft_from_logits(ly2)
        z = (1.0 / (1.0 + np.exp(-np.clip(lz, -700.0, 700.0)))) if opt_out else np.ones((B, Tq), dtype=np.float64)

        u_y2 = (U_p * y2[:, None, :, :, :, :, None, :]).sum(axis=-1)
        u_x2y2 = (u_y2 * x2[:, :, None, :, :, :, :]).sum(axis=-1)

        w_p_eff = P * z[:, None, :, None, None, None] * y1[:, None, :, None, :, None]
        q2_p_num = (w_p_eff[..., None] * u_y2).sum(axis=2)  # (B, Tp, Ap1, Aq1, K, Ap2)
        q2_p = np.where(raw2_p[..., None] > 0.0, q2_p_num / np.maximum(raw2_p[..., None], TINY), 0.0)
        kl2_p = (x2 * (LOG(x2) - log_n2)).sum(axis=-1)
        q1_p = (alpha2_p * ((x2 * q2_p).sum(axis=-1) - tau * kl2_p)).sum(axis=(-2, -1))

        u_x2 = (U_p * x2[:, :, None, :, :, :, :, None]).sum(axis=-2)
        w_q_eff = P * z[:, None, :, None, None, None] * x1[:, :, None, :, None, None]
        q2_q_num = -(w_q_eff[..., None] * u_x2).sum(axis=1)  # (B, Tq, Ap1, Aq1, K, Aq2)
        q2_q = np.where(raw2_q[..., None] > 0.0, q2_q_num / np.maximum(raw2_q[..., None], TINY), 0.0)
        kl2_q = (y2 * (LOG(y2) - log_m2)).sum(axis=-1)
        q1_q = (alpha2_q * ((y2 * q2_q).sum(axis=-1) - tau * kl2_q)).sum(axis=(-3, -1))

        if opt_out:
            v_go_num = (P * x1[:, :, None, :, None, None] * y1[:, None, :, None, :, None] * u_x2y2).sum(axis=(1, 3, 4, 5))
            v_go = v_go_num / np.maximum(alpha1_q, TINY)
            go_q = V_N - v_go
        else:
            go_q = np.zeros((B, Tq), dtype=np.float64)

        if it % look_every == 0 or it == max_iters:
            # Player p exact dilated-KL gap
            q2_p_s = np.where(raw2_p[..., None] > 0.0, q2_p_num / np.maximum(raw2_p[..., None], TINY), 0.0)
            t2p = log_n2 + q2_p_s / tau
            m2p = t2p.max(axis=-1)
            v2p_best = tau * (m2p + np.log(np.exp(t2p - m2p[..., None]).sum(axis=-1)))
            v2p_cur = (x2 * q2_p_s).sum(axis=-1) - tau * kl2_p
            q1p_best = (alpha2_p * v2p_best).sum(axis=(-2, -1))
            q1p_cur = (alpha2_p * v2p_cur).sum(axis=(-2, -1))
            t1p = log_n1 + q1p_best / tau
            m1p = t1p.max(axis=-1)
            v1p_best = tau * (m1p + np.log(np.exp(t1p - m1p[..., None]).sum(axis=-1)))
            v1p_cur = (x1 * q1p_cur).sum(axis=-1) - tau * (x1 * (LOG(x1) - log_n1)).sum(axis=-1)
            gap_p = np.where(alpha1_p > 0.0, v1p_best - v1p_cur, 0.0).max(axis=1)

            # Opponent q exact dilated-KL gap
            q2_q_s = np.where(raw2_q[..., None] > 0.0, q2_q_num / np.maximum(raw2_q[..., None], TINY), 0.0)
            t2q = log_m2 + q2_q_s / tau
            m2q = t2q.max(axis=-1)
            v2q_best = tau * (m2q + np.log(np.exp(t2q - m2q[..., None]).sum(axis=-1)))
            v2q_cur = (y2 * q2_q_s).sum(axis=-1) - tau * kl2_q
            q1q_best = (alpha2_q * v2q_best).sum(axis=(-3, -1))
            q1q_cur = (alpha2_q * v2q_cur).sum(axis=(-3, -1))
            t1q = log_m1 + q1q_best / tau
            m1q = t1q.max(axis=-1)
            v1q_best = tau * (m1q + np.log(np.exp(t1q - m1q[..., None]).sum(axis=-1)))
            v1q_cur = (y1 * q1q_cur).sum(axis=-1) - tau * (y1 * (LOG(y1) - log_m1)).sum(axis=-1)
            gap_q = np.where(alpha1_q > 0.0, v1q_best - v1q_cur, 0.0).max(axis=1)

            gap_z = _left_opt_out(z, go_q, tau).max(axis=1) if opt_out else np.zeros(B, dtype=np.float64)
            g_now = np.maximum(np.maximum(gap_p, gap_q), gap_z)
            max_g = float(g_now.max())
            gaps = g_now
            iters[:] = it
            out_x1, out_x2, out_y1, out_y2, out_z = x1, x2, y1, y2, z
            if max_g <= stop_gap:
                break
            if max_g < best_gap * 0.5:
                best_gap, since = max_g, it
            elif it - since >= 1500:
                step *= 0.5
                best_gap, since = max_g, it

        if old is None:
            hx1, hx2, hy1, hy2, hz = q1_p, q2_p, q1_q, q2_q, go_q
        else:
            hx1 = 2.0 * q1_p - old[0]
            hx2 = 2.0 * q2_p - old[1]
            hy1 = 2.0 * q1_q - old[2]
            hy2 = 2.0 * q2_q - old[3]
            hz = 2.0 * go_q - old[4]
        old = (q1_p, q2_p, q1_q, q2_q, go_q)

        f = 1.0 / (1.0 + step * tau)
        lx1 = f * (lx1 + step * hx1 + step * tau * log_n1)
        lx1 -= lx1.max(axis=-1, keepdims=True)
        lx2 = f * (lx2 + step * hx2 + step * tau * log_n2)
        lx2 -= lx2.max(axis=-1, keepdims=True)
        ly1 = f * (ly1 + step * hy1 + step * tau * log_m1)
        ly1 -= ly1.max(axis=-1, keepdims=True)
        ly2 = f * (ly2 + step * hy2 + step * tau * log_m2)
        ly2 -= ly2.max(axis=-1, keepdims=True)
        if opt_out:
            lz = f * (lz + step * hz)

    u_xy2 = (U_p * out_x2[:, :, None, :, :, :, :, None] * out_y2[:, None, :, :, :, :, None, :]).sum(axis=(-2, -1))
    V_pair = (C1_p[None, ...] * out_x1[:, :, None, :, None, None] * out_y1[:, None, :, None, :, None] * u_xy2).sum(axis=(3, 4, 5))

    return {
        "x1": out_x1,
        "x2": out_x2,
        "y1": out_y1,
        "y2": out_y2,
        "z": out_z,
        "V_pair": V_pair,
        "gaps": gaps,
        "iters": iters,
    }


# ----------------------------------------------------------------------------
# Subcommands: select, solve, read
# ----------------------------------------------------------------------------


def cmd_select(mode: str):
    start_seed, end_seed, target = (1246900, 1246999, 2) if mode == "trial" else (1246000, 1246799, 16)
    HOME.mkdir(parents=True, exist_ok=True)
    selected = []
    scanned = 0
    t_start = time.perf_counter()

    for seed in range(start_seed, end_seed + 1):
        if len(selected) >= target:
            break
        scanned += 1
        t_s = time.perf_counter()
        tpath = export_tree(seed)
        duel = Duel4(tpath)
        if duel.edge < 0.25:
            print(f"  skip {seed}: edge={duel.edge:.3f} < 0.25", flush=True)
            continue
        even_error = duel.nash_conv(duel.even_strat())
        if even_error < 0.05 * duel.span:
            print(f"  skip {seed}: even_error={even_error:.4f} < 0.05*span={0.05 * duel.span:.4f}", flush=True)
            continue
        N_flat, nc_last_1000, t_rough, nc_by_t = duel.cfr_plus_rough(n_passes=1000)
        if nc_last_1000 <= 1e-4 * duel.span:
            print(f"  skip {seed}: settled nc_last_1000={nc_last_1000:.2e} <= 1e-4*span", flush=True)
            continue
        nc_N = nc_by_t[t_rough]
        ratio_N = nc_N / even_error
        if not (0.10 <= ratio_N <= 0.40):
            print(f"  skip {seed}: closest t_rough={t_rough} has nc_N/even={ratio_N:.3f} outside [0.10, 0.40]", flush=True)
            continue
        star_flat, ne_meta = solve_exact_ne(seed, tpath, duel.span)
        nc_star = duel.nash_conv(star_flat)
        if nc_star > GAP_REL * duel.span:
            print(f"  skip {seed}: exact NE missed gap nc_star={nc_star:.2e}", flush=True)
            continue
        tv_max = duel.stage12_tv_max(star_flat)
        if tv_max < 0.05:
            print(f"  skip {seed}: stage12 TV max={tv_max:.4f} < 0.05", flush=True)
            continue

        gdir = HOME / "games" / str(seed)
        gdir.mkdir(parents=True, exist_ok=True)
        N_flat.astype("<f8").tofile(gdir / "N.f64")
        meta = {
            "seed": seed,
            "game": game_name(seed),
            "tree_path": str(tpath),
            "span": duel.span,
            "edge": duel.edge,
            "even_error": even_error,
            "nc_last_1000": nc_last_1000,
            "t_rough": t_rough,
            "nc_N": nc_N,
            "nc_N_over_even": ratio_N,
            "nc_star": nc_star,
            "stage12_tv_max": tv_max,
            "min_N_action": float(N_flat.min()),
            "min_N_bound": 1.0 / (2.0 * (t_rough + 1)),
            "ne_iters": int(ne_meta.get("iterations", 0)),
            "select_wall_s": time.perf_counter() - t_s,
        }
        (gdir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        selected.append(meta)
        print(f"  KEEP {seed} ({len(selected)}/{target}): edge={duel.edge:.3f}, even={even_error:.3f}, t_rough={t_rough}, nc_N/even={ratio_N:.3f}, last1000={nc_last_1000:.2e}, tv={tv_max:.3f}, {meta['select_wall_s']:.2f}s", flush=True)

    manifest = {"mode": mode, "scanned": scanned, "target": target, "wall_s": time.perf_counter() - t_start, "games": selected}
    (HOME / f"selected-{mode}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"select --mode {mode}: kept {len(selected)}/{target} (scanned {scanned}) in {manifest['wall_s']:.2f}s", flush=True)
    if len(selected) < target:
        sys.exit(f"STOP: only found {len(selected)}/{target} qualifying games in [{start_seed}, {end_seed}]")


def cmd_solve(mode: str, arms: list[str] | None = None):
    manifest = json.loads((HOME / f"selected-{mode}.json").read_text(encoding="utf-8"))
    out_dir = HOME / f"results-{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    arm_list = arms or ["D", "L", "R", "L_sym", "R_drop_p", "R_star"]
    t_total = time.perf_counter()

    for gm in manifest["games"]:
        seed = gm["seed"]
        t_g = time.perf_counter()
        duel = Duel4(Path(gm["tree_path"]))
        gdir = HOME / "games" / str(seed)
        N_flat = np.fromfile(gdir / "N.f64", dtype="<f8")
        star_flat = np.fromfile(gdir / "exact-ne.f64", dtype="<f8")
        nc_N = duel.nash_conv(N_flat)
        even_error = gm["even_error"]

        row = dict(gm)
        row["nc_N"] = nc_N
        row["arms"] = {}
        for arm in arm_list:
            res = solve_arm(duel, N_flat, star_flat, arm)
            info = {k: v for k, v in res.items() if k != "strat"}
            info["ratio_N"] = res["nc"] / max(nc_N, FLOOR)
            info["ratio_even"] = res["nc"] / even_error
            info["bad_case"] = int(res["nc"] > nc_N + 0.10 * even_error)
            row["arms"][arm] = info
            print(f"  seed={seed} {arm:11s}: nc={res['nc']:.5f} (nc/N={info['ratio_N']:.3f}, bad={info['bad_case']}, miss={info['n_missed_gap']}, max_gap={info['max_gap_rel']:.2e}, {res['wall_s']:.2f}s)", flush=True)
        row["solve_wall_s"] = time.perf_counter() - t_g
        (out_dir / f"{seed}.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        print(f"  done seed={seed} in {row['solve_wall_s']:.2f}s", flush=True)

    print(f"solve --mode {mode}: finished {len(manifest['games'])} games in {time.perf_counter() - t_total:.2f}s", flush=True)


def partition_r1_r5(d_holds: bool, l_holds: bool, r_holds: bool) -> str:
    """Strictly disjoint 8/8 partition of (D_HOLDS, L_HOLDS, R_HOLDS) into R1-R5."""
    if l_holds and not d_holds:
        return "R1"
    if d_holds and l_holds:
        return "R2"
    if r_holds and not l_holds and not d_holds:
        return "R3"
    if d_holds and not l_holds:
        return "R4"
    return "R5"


def paired_t_ci_contrast(num: np.ndarray, den: np.ndarray, floor: float = FLOOR) -> dict:
    """Paired log-ratio 95% t-CI contrast (HELPS < 0.85 & wins >= 12/16; HURTS > 1.15 & wins <= 4/16)."""
    n = len(num)
    lr = np.log((num + floor) / (den + floor))
    mean_lr = float(lr.mean())
    se_lr = float(lr.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    t_crit = float(stats.t.ppf(0.975, df=n - 1)) if n > 1 else 0.0
    gmean = math.exp(mean_lr)
    lo = math.exp(mean_lr - t_crit * se_lr)
    hi = math.exp(mean_lr + t_crit * se_lr)
    wins = int((num < den).sum())
    if n == 16:
        if hi < 0.85 and wins >= 12:
            verdict = "HELPS"
        elif lo > 1.15 and wins <= 4:
            verdict = "HURTS"
        else:
            verdict = "UNDECIDED"
    else:
        verdict = "TRIAL"
    return {"gmean": gmean, "ci_lo": lo, "ci_hi": hi, "wins": wins, "n": n, "verdict": verdict}


def cmd_read(mode: str):
    manifest = json.loads((HOME / f"selected-{mode}.json").read_text(encoding="utf-8"))
    res_dir = HOME / f"results-{mode}"
    rows = [json.loads((res_dir / f"{gm['seed']}.json").read_text(encoding="utf-8")) for gm in manifest["games"]]
    n = len(rows)

    arm_names = list(rows[0]["arms"].keys())
    flat_rows = []
    for r in rows:
        base = {k: r[k] for k in ("seed", "game", "span", "edge", "even_error", "nc_last_1000", "t_rough", "nc_N", "nc_N_over_even", "nc_star", "stage12_tv_max", "min_N_action", "solve_wall_s")}
        for arm in arm_names:
            a = r["arms"][arm]
            for fld in ("nc", "ratio_N", "ratio_even", "bad_case", "n_missed_gap", "max_gap_rel", "error_first_fixed", "error_second_fixed", "wall_s"):
                if fld in a:
                    base[f"{arm}_{fld}"] = a[fld]
        flat_rows.append(base)

    # Topic 81 Part 2 gate for each arm
    arm_gates = {}
    for arm in arm_names:
        ncs = np.array([r["arms"][arm]["nc"] for r in rows], dtype=np.float64)
        nc_Ns = np.array([r["nc_N"] for r in rows], dtype=np.float64)
        ratios = ncs / np.maximum(nc_Ns, FLOOR)
        bads = int(sum(r["arms"][arm]["bad_case"] for r in rows))
        med = float(np.median(ratios))
        missed = int(sum(r["arms"][arm]["n_missed_gap"] for r in rows))
        max_gap_rel = float(max(r["arms"][arm]["max_gap_rel"] for r in rows))
        holds = (bads <= 1) and (med < 1.0)
        arm_gates[arm] = {
            "bad_cases": bads,
            "median_ratio_N": med,
            "mean_ratio_N": float(ratios.mean()),
            "holds": bool(holds),
            "n_missed_gap": missed,
            "max_gap_rel": max_gap_rel,
        }

    d_h = arm_gates["D"]["holds"]
    l_h = arm_gates["L"]["holds"]
    r_h = arm_gates["R"]["holds"]
    r_code = partition_r1_r5(d_h, l_h, r_h)

    nc_arr = {a: np.array([r["arms"][a]["nc"] for r in rows], dtype=np.float64) for a in arm_names}
    nc_N_arr = np.array([r["nc_N"] for r in rows], dtype=np.float64)
    contrasts = {
        "O1_L_over_D": paired_t_ci_contrast(nc_arr["L"], nc_arr["D"]),
        "O2_R_over_L": paired_t_ci_contrast(nc_arr["R"], nc_arr["L"]),
        "O3_L_over_N": paired_t_ci_contrast(nc_arr["L"], nc_N_arr),
        "O4_R_over_N": paired_t_ci_contrast(nc_arr["R"], nc_N_arr),
    }
    if "L_sym" in nc_arr:
        contrasts["S1_L_sym_over_L"] = paired_t_ci_contrast(nc_arr["L_sym"], nc_arr["L"])
    if "R_drop_p" in nc_arr:
        contrasts["S2_R_drop_p_over_R"] = paired_t_ci_contrast(nc_arr["R_drop_p"], nc_arr["R"])
    if "R_star" in nc_arr:
        contrasts["S3_R_star_over_R"] = paired_t_ci_contrast(nc_arr["R_star"], nc_arr["R"])

    summary = {
        "mode": mode,
        "n": n,
        "triple_D_L_R": [d_h, l_h, r_h],
        "partition": r_code,
        "arm_gates": arm_gates,
        "contrasts": contrasts,
    }

    print(f"\n=== T65 {mode.upper()} SUMMARY (n={n}) ===")
    print(f"Triple (D_HOLDS, L_HOLDS, R_HOLDS) = ({d_h}, {l_h}, {r_h}) -> {r_code}")
    for arm, g in arm_gates.items():
        print(f"  {arm:11s}: bad={g['bad_cases']:2d}/{n}, med(nc/N)={g['median_ratio_N']:.4f}, holds={str(g['holds']):5s}, missed_gap={g['n_missed_gap']}, max_gap_rel={g['max_gap_rel']:.2e}")
    print("Paired log-ratio 95% t-CIs:")
    for name, c in contrasts.items():
        print(f"  {name:16s}: gmean={c['gmean']:.4f} [{c['ci_lo']:.4f}, {c['ci_hi']:.4f}], wins={c['wins']}/{c['n']} -> {c['verdict']}")

    if mode == "main":
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        # Games CSV
        with open(RESULTS_DIR / "th65-games.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(flat_rows[0].keys()))
            w.writeheader()
            w.writerows(flat_rows)
        # Summary CSV
        sum_rows = []
        for arm, g in arm_gates.items():
            sum_rows.append({"kind": "arm", "name": arm, **g})
        for cname, c in contrasts.items():
            sum_rows.append({"kind": "contrast", "name": cname, **c})
        all_keys = sorted({k for sr in sum_rows for k in sr.keys()})
        with open(RESULTS_DIR / "th65-summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=all_keys)
            w.writeheader()
            w.writerows(sum_rows)
        (RESULTS_DIR / "th65-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Wrote {RESULTS_DIR / 'th65-{games.csv,summary.csv,summary.json}'}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("select")
    ps.add_argument("--mode", choices=["trial", "main"], required=True)
    pv = sub.add_parser("solve")
    pv.add_argument("--mode", choices=["trial", "main"], required=True)
    pr = sub.add_parser("read")
    pr.add_argument("--mode", choices=["trial", "main"], required=True)
    args = p.parse_args()
    if args.cmd == "select":
        cmd_select(args.mode)
    elif args.cmd == "solve":
        cmd_solve(args.mode)
    elif args.cmd == "read":
        cmd_read(args.mode)


if __name__ == "__main__":
    main()
