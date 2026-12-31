"""Topic T27: Controlled exact-q rare-threat game ladder (q in {0.50, 0.20, 0.10, 0.05, 0.02}).

Builds n = 8 paired bases (1,201,000-1,201,799; trial base in 1,201,900-1,201,999) x 5 q levels
= 40 exact-NE games (5 trial games), exporting BOTH:
  - Lab binary `.tree` files (`th_games.Game.from_tree(...).save(path)`) verified with
    `lab-cb01a5a.exe info file:<path>`
  - Learner `.json` files (`t29_learn.Game` format) with locked 6-dim infoset encoding
    `[is_p0, is_p1, onehot_4(s)]`.

Each game has 4 decoupled uniform public states s in {0, 1, 2, 3} (29 nodes = 1 chance + 4 P1
+ 8 P2 + 16 leaves; NI = 8, L = 16). Each state s is an independent 2x2 subgame with base-drawn
q2_s in [0.30, 0.45], random action-label flips (perm0_s, perm1_s), and exact payoff matrix:
    M(q, q2) = [[1, 1 - (1 - q) * s],
                [1 - (1 - q2) * s, 1 - (1 - q - q2) * s]],   s = 2 / (1 - min(q, q2))
Guarantees (verified by exact LP on every game):
  - lp_nash_conv <= 1e-14
  - low == -1.0, high == +1.0, range == 2.0
  - rot == 4 (couplings == 4), free == (0, 0)
  - P1 min eq share == q (<= 1e-12) at every P1 infoset
  - Global least_share == q for q <= 0.20 (and min(q, min(q2_s)) in general)

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python experiments/th27_games.py trial [--out F:/claude-hdd-scratch/theory/T27/trial]
    python experiments/th27_games.py build [--out F:/claude-hdd-scratch/theory/T27/main]
                                           [--trial-manifest F:/claude-hdd-scratch/theory/T27/trial_manifest.json]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import th_games as G  # noqa: E402

LAB_BIN = Path("F:/claude-hdd-scratch/theory/bin/lab-cb01a5a.exe")
LAB_COMMIT = "cb01a5a283dea13658df4f974b4cf1c76e96d7a3"
LAB_EXPECTED_SHA256 = "51c8664a8e368f5bb0ba9f7e6e0426fb2c49097eb585f6624628721ee0121098"

HOME = Path("F:/claude-hdd-scratch/theory/T27")
DEFAULT_TRIAL_MANIFEST = HOME / "trial_manifest.json"
DEFAULT_MAIN_MANIFEST = HOME / "main_manifest.json"

N_STATES = 4
EXPECTED_NODES = 29
EXPECTED_LEAVES = 16
EXPECTED_NI = 8
EXPECTED_ROT = 4

Q_LEVELS = (0.50, 0.20, 0.10, 0.05, 0.02)
Q2_LO = 0.30
Q2_HI = 0.45

N_TRIAL_BASES = 1
N_MAIN_BASES = 8
MAIN_SEED_START = 1201000
MAIN_SEED_MAX = 1201799
TRIAL_SEED_START = 1201900
TRIAL_SEED_MAX = 1201999


def binary_sha256(path: Path = LAB_BIN) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_sha256_prefix(path: Path, n_hex: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n_hex]


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def lab_cmd(*args: str, binary: Path = LAB_BIN) -> str:
    if not binary.exists():
        raise FileNotFoundError(f"Pinned lab binary missing: {binary}")
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    proc = subprocess.run(
        [str(binary), *map(str, args)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"lab {' '.join(map(str, args))} failed (rc={proc.returncode}):\n{proc.stderr[-1000:]}")
    return proc.stdout


def parse_csv_rows(text: str) -> list[dict[str, str]]:
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    reader = csv.DictReader(io.StringIO("\n".join(lines)))
    return [{k.strip(): v.strip() for k, v in row.items() if k is not None} for row in reader]


def lab_info(tree_spec: str, binary: Path = LAB_BIN) -> dict:
    out = lab_cmd("info", tree_spec, binary=binary)
    rows = parse_csv_rows(out)
    if len(rows) != 1:
        raise RuntimeError(f"Expected 1 info row for {tree_spec}, got {len(rows)}: {out}")
    r = rows[0]
    pmin = float(r["payoff_min"])
    pmax = float(r["payoff_max"])
    return dict(
        nodes=int(r["nodes"]),
        terminals=int(r["terminals"]),
        chance_nodes=int(r["chance_nodes"]),
        infosets_p1=int(r["infosets_p1"]),
        infosets_p2=int(r["infosets_p2"]),
        actions_total=int(r["actions"]),
        max_actions=int(r["max_actions"]),
        depth=int(r["depth"]),
        payoff_min=pmin,
        payoff_max=pmax,
        payoff_range=pmax - pmin,
        uniform_nash_conv=float(r["uniform_nash_conv"]),
    )


def q_tag(q: float) -> str:
    return f"q{int(round(q * 100)):02d}"


def game_name(base_seed: int, q: float) -> str:
    return f"rt_b{int(base_seed)}_{q_tag(q)}"


def tree_file_spec(tree_path: Path) -> str:
    return "file:" + tree_path.as_posix()


def draw_base_params(base_seed: int) -> dict:
    """Deterministically draw 4 independent subgame parameters (q2_s, perm0_s, perm1_s) for a base."""
    rng = random.Random(int(base_seed))
    q2 = [rng.uniform(Q2_LO, Q2_HI) for _ in range(N_STATES)]
    perm0 = [rng.randint(0, 1) for _ in range(N_STATES)]
    perm1 = [rng.randint(0, 1) for _ in range(N_STATES)]
    sig_payload = json.dumps(dict(q2=[round(x, 12) for x in q2], perm0=perm0, perm1=perm1), sort_keys=True)
    base_hash = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:16]
    return dict(
        base_seed=int(base_seed),
        q2=q2,
        perm0=perm0,
        perm1=perm1,
        base_hash=base_hash,
    )


def payoff_matrix(q: float, q2: float, perm0: int = 0, perm1: int = 0) -> np.ndarray:
    """Exact 2x2 rare-threat payoff matrix M(q, q2) with exact range == 2.0 and unique NE (q, q2)."""
    if not (0.0 < q <= 0.50 and 0.0 < q2 < 0.50):
        raise ValueError(f"Expected 0 < q <= 0.50 and 0 < q2 < 0.50, got q={q}, q2={q2}")
    s_scale = 2.0 / (1.0 - min(q, q2))
    a = 1.0
    b = 1.0 - (1.0 - q) * s_scale
    c = 1.0 - (1.0 - q2) * s_scale
    d = 1.0 - (1.0 - q - q2) * s_scale
    M = np.array([[a, b], [c, d]], dtype=np.float64)
    if int(perm0) == 1:
        M = M[[1, 0], :]
    if int(perm1) == 1:
        M = M[:, [1, 0]]
    return M


def analytical_ne_value(q: float, q2: float) -> float:
    s_scale = 2.0 / (1.0 - min(q, q2))
    return 1.0 - (1.0 - q) * (1.0 - q2) * s_scale


def build_th_game(base_params: dict, q: float, name: str | None = None) -> G.Game:
    """Construct exact 29-node 4-public-state 2x2 tree in th_games."""
    gname = name or game_name(base_params["base_seed"], q)
    branches = []
    for s in range(N_STATES):
        M = payoff_matrix(q, base_params["q2"][s], base_params["perm0"][s], base_params["perm1"][s])
        p1_moves = {}
        for a0 in (0, 1):
            p2_moves = {a1: G.End(float(M[a0, a1])) for a1 in (0, 1)}
            p1_moves[a0] = G.Decision(1, f"p2_s{s}", p2_moves)
        branches.append((1.0 / N_STATES, G.Decision(0, f"p1_s{s}", p1_moves)))
    return G.Game.from_tree(G.Chance(branches), name=gname)


def build_t29_dict(base_params: dict, q: float, name: str | None = None) -> dict:
    """Construct exact t29_learn.Game JSON dict with locked 6-dim inputs [is_p0, is_p1, onehot_4(s)]."""
    gname = name or game_name(base_params["base_seed"], q)
    # Infosets 0..3: P0 states s=0..3; infosets 4..7: P1 states s=0..3
    player = [0] * N_STATES + [1] * N_STATES
    legal = [[0, 1] for _ in range(EXPECTED_NI)]
    before = [-1] * EXPECTED_NI
    inputs = []
    for s in range(N_STATES):
        oh = [1.0 if j == s else 0.0 for j in range(N_STATES)]
        inputs.append([1.0, 0.0, *oh])
    for s in range(N_STATES):
        oh = [1.0 if j == s else 0.0 for j in range(N_STATES)]
        inputs.append([0.0, 1.0, *oh])

    chance = []
    value = []
    own = []
    p_state = 1.0 / N_STATES
    for s in range(N_STATES):
        M = payoff_matrix(q, base_params["q2"][s], base_params["perm0"][s], base_params["perm1"][s])
        i0 = s
        i1 = N_STATES + s
        for a0 in (0, 1):
            for a1 in (0, 1):
                chance.append(p_state)
                value.append(float(M[a0, a1]))
                own.append([[i0 * 2 + a0], [i1 * 2 + a1]])

    assert len(value) == EXPECTED_LEAVES
    lo, hi = min(value), max(value)
    assert abs(lo - (-1.0)) <= 1e-14 and abs(hi - 1.0) <= 1e-14
    return dict(
        game=gname,
        base_seed=int(base_params["base_seed"]),
        q=float(q),
        q2=[float(x) for x in base_params["q2"]],
        perm0=[int(x) for x in base_params["perm0"]],
        perm1=[int(x) for x in base_params["perm1"]],
        actions=2,
        player=player,
        legal=legal,
        before=before,
        inputs=inputs,
        chance=chance,
        value=value,
        own=own,
    )


def map_t29_to_th_sigma(g_th: G.Game, pol_t29) -> list[np.ndarray]:
    """Map t29_learn (NI=8 x A=2) behavioral policy array to th_games strategy pair [sig0, sig1]."""
    sigma = [np.ones(side.n, dtype=np.float64) for side in g_th.side]
    for p, side in enumerate(g_th.side):
        for idx, key in enumerate(side.keys):
            # key is "p1_s{s}" for p==0 or "p2_s{s}" for p==1
            s = int(str(key).split("_s")[1])
            t29_i = s if p == 0 else (N_STATES + s)
            s0 = int(side.start[idx])
            acts = side.acts[idx]
            row = pol_t29[t29_i]
            for offset, act in enumerate(acts):
                sigma[p][s0 + offset] = float(row[int(act)])
    return sigma


def map_th_sigma_to_t29(g_th: G.Game, sigma: list[np.ndarray]) -> list[list[float]]:
    """Map th_games strategy pair [sig0, sig1] to t29_learn (NI=8 x A=2) behavioral policy."""
    pol = [[0.0, 0.0] for _ in range(EXPECTED_NI)]
    for p, side in enumerate(g_th.side):
        for idx, key in enumerate(side.keys):
            s = int(str(key).split("_s")[1])
            t29_i = s if p == 0 else (N_STATES + s)
            s0 = int(side.start[idx])
            acts = side.acts[idx]
            for offset, act in enumerate(acts):
                pol[t29_i][int(act)] = float(sigma[p][s0 + offset])
    return pol


def dropped_metrics(g_th: G.Game, sol: G.Solution, sigma_learned: list[np.ndarray], base_params: dict) -> dict:
    """Measure dropped LP-used actions (< 1e-3 and < 1e-2) overall and specifically on P1's rare-threat actions."""
    n_all = n_1e3 = n_1e2 = 0
    n_rare = n_rare_1e3 = n_rare_1e2 = 0
    min_all = 1.0
    min_rare = 1.0
    rare_probs = []

    for p, side in enumerate(g_th.side):
        for idx, key in enumerate(side.keys):
            s = int(str(key).split("_s")[1])
            s0 = int(side.start[idx])
            acts = side.acts[idx]
            rare_act = int(base_params["perm0"][s]) if p == 0 else -1
            for offset, act in enumerate(acts):
                seq = s0 + offset
                if not bool(sol.used[p][seq]):
                    continue
                pl = float(sigma_learned[p][seq])
                n_all += 1
                min_all = min(min_all, pl)
                if pl < 1e-3:
                    n_1e3 += 1
                if pl < 1e-2:
                    n_1e2 += 1
                if p == 0 and int(act) == rare_act:
                    n_rare += 1
                    min_rare = min(min_rare, pl)
                    rare_probs.append(pl)
                    if pl < 1e-3:
                        n_rare_1e3 += 1
                    if pl < 1e-2:
                        n_rare_1e2 += 1

    assert n_all == 16 and n_rare == N_STATES, (n_all, n_rare)
    return dict(
        n_lp_used=n_all,
        dropped_1e3=n_1e3 / n_all,
        dropped_1e2=n_1e2 / n_all,
        dropped_1e3_p1_rare=n_rare_1e3 / n_rare,
        dropped_1e2_p1_rare=n_rare_1e2 / n_rare,
        min_prob_all=min_all,
        min_prob_p1_rare=min_rare,
        mean_prob_p1_rare=float(np.mean(rare_probs)),
    )


def verify_game_lp(g_th: G.Game, base_params: dict, q: float) -> dict:
    """Solve game with exact LP and assert every pre-registered mathematical invariant."""
    sol = G.solve(g_th, inner=True)
    tr = G.traits(g_th, sol)

    assert len(g_th.nodes) == EXPECTED_NODES, f"nodes={len(g_th.nodes)}"
    assert len(g_th.end_value) == EXPECTED_LEAVES, f"ends={len(g_th.end_value)}"
    assert tr["sets"] == [N_STATES, N_STATES], f"sets={tr['sets']}"
    assert sol.nash_conv <= 1e-14, f"{g_th.name}: lp_nash_conv={sol.nash_conv:.3e} > 1e-14"
    assert abs(g_th.low - (-1.0)) <= 1e-14, f"{g_th.name}: low={g_th.low}"
    assert abs(g_th.high - 1.0) <= 1e-14, f"{g_th.name}: high={g_th.high}"
    assert abs(g_th.range - 2.0) <= 1e-14, f"{g_th.name}: range={g_th.range}"
    assert tr["couplings"] == EXPECTED_ROT, f"{g_th.name}: rot={tr['couplings']} != {EXPECTED_ROT}"
    assert tuple(sol.free) == (0, 0), f"{g_th.name}: free={sol.free} != (0, 0)"

    # Verify analytical NE shares at every infoset
    p1_min_shares = []
    p2_min_shares = []
    expected_val = 0.0
    for s in range(N_STATES):
        expected_val += analytical_ne_value(q, base_params["q2"][s]) / N_STATES

    for p, side in enumerate(g_th.side):
        for idx, key in enumerate(side.keys):
            s = int(str(key).split("_s")[1])
            s0 = int(side.start[idx])
            acts = side.acts[idx]
            probs = {int(act): float(sol.sigma[p][s0 + off]) for off, act in enumerate(acts)}
            if p == 0:
                rare_a = int(base_params["perm0"][s])
                assert abs(probs[rare_a] - q) <= 1e-12, f"{g_th.name} p1_s{s}: got {probs[rare_a]}, want {q}"
                assert abs(min(probs.values()) - q) <= 1e-12, f"{g_th.name} p1_s{s}: min={min(probs.values())}"
                p1_min_shares.append(min(probs.values()))
            else:
                q2_s = float(base_params["q2"][s])
                rare_a = int(base_params["perm1"][s])
                assert abs(probs[rare_a] - q2_s) <= 1e-12, f"{g_th.name} p2_s{s}: got {probs[rare_a]}, want {q2_s}"
                p2_min_shares.append(min(probs.values()))

    assert abs(sol.value - expected_val) <= 1e-12, f"{g_th.name}: val={sol.value} != {expected_val}"

    expected_least = min(q, min(base_params["q2"]))
    assert abs(float(tr["least_share"]) - expected_least) <= 1e-12, (
        f"{g_th.name}: least_share={tr['least_share']} != {expected_least}"
    )
    if q <= 0.20 + 1e-12:
        assert abs(float(tr["least_share"]) - q) <= 1e-12, (
            f"{g_th.name}: global least_share={tr['least_share']} != q={q}"
        )

    uni_nc = float(g_th.nash_conv(g_th.plans(g_th.uniform())))
    assert uni_nc > 1e-4, f"{g_th.name}: uniform_nash_conv={uni_nc} too small"

    return dict(
        lp_nash_conv=float(sol.nash_conv),
        lp_value=float(sol.value),
        payoff_low=float(g_th.low),
        payoff_high=float(g_th.high),
        payoff_range=float(g_th.range),
        rot=int(tr["couplings"]),
        free0=int(sol.free[0]),
        free1=int(sol.free[1]),
        p1_min_eq_share=float(min(p1_min_shares)),
        p1_max_eq_share_err=float(max(abs(x - q) for x in p1_min_shares)),
        p2_min_eq_share=float(min(p2_min_shares)),
        p2_max_eq_share=float(max(p2_min_shares)),
        least_share=float(tr["least_share"]),
        coupling_max=float(tr["coupling_max"]),
        coupling_min=float(tr["coupling_min"]),
        uniform_nash_conv=uni_nc,
    )


class DedupFilter:
    """Exact base_seed, base_hash, game-name, and .tree SHA-256 deduplication filter."""

    def __init__(self) -> None:
        self.base_seeds: set[int] = set()
        self.base_hashes: set[str] = set()
        self.games: set[str] = set()
        self.tree_hashes: set[str] = set()
        self.sources: list[dict] = []

    def load_manifest(self, path: Path) -> int:
        if not path.exists():
            raise FileNotFoundError(f"Dedup manifest not found: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        n_bases = 0
        for b in data.get("bases", []):
            self.base_seeds.add(int(b["base_seed"]))
            if b.get("base_hash"):
                self.base_hashes.add(str(b["base_hash"]))
            n_bases += 1
        for rec in data.get("games", []):
            self.base_seeds.add(int(rec["base_seed"]))
            if rec.get("base_hash"):
                self.base_hashes.add(str(rec["base_hash"]))
            if rec.get("game"):
                self.games.add(str(rec["game"]))
            if rec.get("tree_hash"):
                self.tree_hashes.add(str(rec["tree_hash"]))
        self.sources.append(dict(path=str(path), n_bases=n_bases, n_games=len(data.get("games", []))))
        return n_bases

    def is_dup_base(self, base_seed: int, base_hash: str) -> bool:
        return int(base_seed) in self.base_seeds or str(base_hash) in self.base_hashes

    def is_dup_game(self, gname: str, tree_hash: str) -> bool:
        return str(gname) in self.games or str(tree_hash) in self.tree_hashes

    def add_base(self, base_seed: int, base_hash: str) -> None:
        self.base_seeds.add(int(base_seed))
        self.base_hashes.add(str(base_hash))

    def add_game(self, gname: str, tree_hash: str) -> None:
        self.games.add(str(gname))
        self.tree_hashes.add(str(tree_hash))


def build_manifest(
    mode: str,
    out_dir: Path,
    manifest_json: Path,
    trial_manifest: Path | None = None,
    n_bases: int | None = None,
    seed_start: int | None = None,
    seed_max: int | None = None,
    binary: Path = LAB_BIN,
) -> dict:
    assert mode in ("trial", "main"), mode
    target_bases = int(n_bases) if n_bases is not None else (N_TRIAL_BASES if mode == "trial" else N_MAIN_BASES)
    lo = int(seed_start) if seed_start is not None else (TRIAL_SEED_START if mode == "trial" else MAIN_SEED_START)
    hi = int(seed_max) if seed_max is not None else (TRIAL_SEED_MAX if mode == "trial" else MAIN_SEED_MAX)

    dedup = DedupFilter()
    if trial_manifest is not None:
        dedup.load_manifest(trial_manifest)

    bin_sha = binary_sha256(binary)
    if bin_sha.lower() != LAB_EXPECTED_SHA256.lower():
        raise RuntimeError(f"Pinned binary SHA-256 mismatch: got {bin_sha}, want {LAB_EXPECTED_SHA256}")

    trees_dir = out_dir / "trees"
    json_dir = out_dir / "json"
    trees_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    bases: list[dict] = []
    games: list[dict] = []
    dup_skipped = 0
    tried_bases = 0

    for seed in range(lo, hi + 1):
        if len(bases) >= target_bases:
            break
        tried_bases += 1
        bp = draw_base_params(seed)
        if dedup.is_dup_base(seed, bp["base_hash"]):
            dup_skipped += 1
            print(f"[DUP ] base_seed={seed} base_hash={bp['base_hash']} skipped by dedup filter", flush=True)
            continue

        base_idx = len(bases)
        base_games = []
        dup_tree_hit = False

        for q in Q_LEVELS:
            gname = game_name(seed, q)
            g_th = build_th_game(bp, q, name=gname)
            lp = verify_game_lp(g_th, bp, q)

            tree_path = trees_dir / f"{gname}.tree"
            g_th.save(str(tree_path))
            thash = file_sha256_prefix(tree_path, 16)
            if dedup.is_dup_game(gname, thash):
                dup_tree_hit = True
                break

            tspec = tree_file_spec(tree_path)
            info = lab_info(tspec, binary=binary)
            assert info["nodes"] == EXPECTED_NODES, info
            assert info["terminals"] == EXPECTED_LEAVES, info
            assert info["infosets_p1"] == N_STATES and info["infosets_p2"] == N_STATES, info
            assert abs(info["payoff_min"] - (-1.0)) <= 1e-12 and abs(info["payoff_max"] - 1.0) <= 1e-12, info
            assert abs(info["uniform_nash_conv"] - lp["uniform_nash_conv"]) <= 1e-5, (
                info["uniform_nash_conv"], lp["uniform_nash_conv"]
            )

            t29_dict = build_t29_dict(bp, q, name=gname)
            json_path = json_dir / f"{gname}.json"
            atomic_write_text(json_path, json.dumps(t29_dict))

            rec = dict(
                base_idx=base_idx,
                base_seed=int(seed),
                base_hash=bp["base_hash"],
                q=float(q),
                q_tag=q_tag(q),
                game=gname,
                tree_file=tree_path.as_posix(),
                tree_spec=tspec,
                tree_hash=thash,
                json_path=json_path.as_posix(),
                nodes=EXPECTED_NODES,
                terminals=EXPECTED_LEAVES,
                ni=EXPECTED_NI,
                q2_0=bp["q2"][0],
                q2_1=bp["q2"][1],
                q2_2=bp["q2"][2],
                q2_3=bp["q2"][3],
                perm0="".join(str(x) for x in bp["perm0"]),
                perm1="".join(str(x) for x in bp["perm1"]),
                **lp,
            )
            base_games.append(rec)

        if dup_tree_hit:
            dup_skipped += 1
            for r in base_games:
                Path(r["tree_file"]).unlink(missing_ok=True)
                Path(r["json_path"]).unlink(missing_ok=True)
            continue

        dedup.add_base(seed, bp["base_hash"])
        for r in base_games:
            dedup.add_game(r["game"], r["tree_hash"])

        bases.append(dict(base_idx=base_idx, **bp))
        games.extend(base_games)
        q2_str = ",".join(f"{x:.3f}" for x in bp["q2"])
        print(
            f"  [{mode}] base {base_idx}/{target_bases - 1} seed={seed} q2=[{q2_str}] "
            f"perm0={bp['perm0']} perm1={bp['perm1']} "
            f"lp_nc_max={max(r['lp_nash_conv'] for r in base_games):.2e} (5 q-levels OK)",
            flush=True,
        )

    if len(bases) < target_bases:
        raise RuntimeError(f"Only built {len(bases)}/{target_bases} bases in [{lo}, {hi}]")

    elapsed = time.time() - t0
    manifest = dict(
        topic="T27",
        mode=mode,
        binary=str(binary),
        binary_commit=LAB_COMMIT,
        binary_sha256=bin_sha,
        q_levels=list(Q_LEVELS),
        q2_range=[Q2_LO, Q2_HI],
        n_bases=len(bases),
        n_games=len(games),
        tried_bases=tried_bases,
        dup_skipped=dup_skipped,
        dedup_sources=dedup.sources,
        elapsed_s=round(elapsed, 3),
        bases=bases,
        games=games,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(manifest_json, json.dumps(manifest, indent=2) + "\n")

    csv_cols = [
        "base_idx", "base_seed", "base_hash", "q", "q_tag", "game", "tree_hash",
        "nodes", "terminals", "ni", "payoff_low", "payoff_high", "payoff_range",
        "rot", "free0", "free1", "lp_nash_conv", "lp_value", "uniform_nash_conv",
        "p1_min_eq_share", "p1_max_eq_share_err", "p2_min_eq_share", "p2_max_eq_share",
        "least_share", "coupling_max", "coupling_min",
        "q2_0", "q2_1", "q2_2", "q2_3", "perm0", "perm1",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=csv_cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(games)
    atomic_write_text(out_dir / "manifest.csv", buf.getvalue())

    print(
        f"[{mode}] built {len(bases)} bases x {len(Q_LEVELS)} q = {len(games)} exact games in {elapsed:.2f}s "
        f"(dup_skipped={dup_skipped}) -> {manifest_json}",
        flush=True,
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("trial", help="Build 1-base (5-game) trial manifest on 1,201,900-1,201,999")
    pt.add_argument("--out", type=Path, default=HOME / "trial")
    pt.add_argument("--manifest", type=Path, default=DEFAULT_TRIAL_MANIFEST)

    pb = sub.add_parser("build", help="Build 8-base (40-game) main manifest on 1,201,000-1,201,799 with trial dedup")
    pb.add_argument("--out", type=Path, default=HOME / "main")
    pb.add_argument("--manifest", type=Path, default=DEFAULT_MAIN_MANIFEST)
    pb.add_argument("--trial-manifest", type=Path, default=DEFAULT_TRIAL_MANIFEST)

    args = ap.parse_args()
    if args.cmd == "trial":
        build_manifest("trial", args.out, args.manifest, trial_manifest=None)
    else:
        if not args.trial_manifest.exists():
            raise FileNotFoundError(
                f"T27 dedup discipline requires trial manifest before main build: {args.trial_manifest} not found!"
            )
        build_manifest("main", args.out, args.manifest, trial_manifest=args.trial_manifest)


if __name__ == "__main__":
    main()
