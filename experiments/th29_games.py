"""Topic T29: Controlled exact-q rare-threat game builder for P2-rare & two-sided families.

Builds two exact paired rare-threat families (n = 8 independent paired bases per family x 5 q levels
= 80 exact-NE games; trial: 1 base per family x 5 q = 10 games), exporting lab binary `.tree` files
verified with both exact HiGHS LP (`th_games.solve(..., inner=True)`) and `lab-cb01a5a.exe info`:

  - Family A (`p2_rare`, q in {0.50, 0.20, 0.10, 0.05, 0.02}):
      Main bases from 1,204,000-1,204,399 (trial 1,204,900-1,204,949).
      Each state s in {0..3} draws q1_s in [0.30, 0.45] and sets q2_s = q, with random action
      label flips (perm0_s, perm1_s) and exact payoff matrix M(q1_s, q).
      Guarantees: lp_nc <= 1e-14, range == 2.0, rot == 4, free == (0, 0),
      exact P2 min eq share == q (<= 1e-12), global least_share == q for q <= 0.20.

  - Family B (`two_sided`, q in {0.35, 0.20, 0.10, 0.05, 0.02}):
      Main bases from 1,204,400-1,204,799 (trial 1,204,950-1,204,999).
      Each state s in {0..3} sets q1_s = q and q2_s = q * m_s with m_s in [0.85, 1.15]
      (all q2_s <= 0.4025 < 0.50, all 4 states distinct), with random action flips (perm0_s, perm1_s).
      Guarantees: lp_nc <= 1e-14, range == 2.0, rot == 4, free == (0, 0),
      p1_min_eq_share == q (<= 1e-12), p2_eq_share_s == q * m_s (<= 1e-12),
      least_share == min(q, min_s(q * m_s)) (<= 1e-12).

Shared deduplication (`DedupFilter.load_csv` + `load_manifest`) loads `trial_manifest.json` and
`results/th27-games.csv` into one shared filter across both `p2_rare` and `two_sided`.

CLI (run under C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe):
    python experiments/th29_games.py trial [--out F:/claude-hdd-scratch/theory/T29/trial]
    python experiments/th29_games.py build [--out F:/claude-hdd-scratch/theory/T29/main]
                                           [--trial-manifest F:/claude-hdd-scratch/theory/T29/trial_manifest.json]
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

HOME = Path("F:/claude-hdd-scratch/theory/T29")
DEFAULT_TRIAL_MANIFEST = HOME / "trial_manifest.json"
DEFAULT_MAIN_MANIFEST = HOME / "main_manifest.json"
DEFAULT_TH27_CSV = SCRIPT_DIR.parent / "results" / "th27-games.csv"

N_STATES = 4
EXPECTED_NODES = 29
EXPECTED_LEAVES = 16
EXPECTED_NI = 8
EXPECTED_ROT = 4

N_TRIAL_BASES_PER_FAMILY = 1
N_MAIN_BASES_PER_FAMILY = 8

FAMILIES = ("p2_rare", "two_sided")

Q1_LO = 0.30
Q1_HI = 0.45
M_LO = 0.85
M_HI = 1.15

FAMILY_CONFIG: dict[str, dict] = {
    "p2_rare": dict(
        prefix="p2r",
        q_levels=(0.50, 0.20, 0.10, 0.05, 0.02),
        q_max=0.50,
        q_min=0.02,
        main_seed_start=1204000,
        main_seed_max=1204399,
        trial_seed_start=1204900,
        trial_seed_max=1204949,
    ),
    "two_sided": dict(
        prefix="two",
        q_levels=(0.35, 0.20, 0.10, 0.05, 0.02),
        q_max=0.35,
        q_min=0.02,
        main_seed_start=1204400,
        main_seed_max=1204799,
        trial_seed_start=1204950,
        trial_seed_max=1204999,
    ),
}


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


def game_name(family: str, base_seed: int, q: float) -> str:
    prefix = FAMILY_CONFIG[family]["prefix"]
    return f"{prefix}_b{int(base_seed)}_{q_tag(q)}"


def tree_file_spec(tree_path: Path) -> str:
    return "file:" + tree_path.as_posix()


def draw_base_params(family: str, base_seed: int) -> dict:
    """Deterministically draw 4 independent subgame parameters for a base of `family`."""
    if family not in FAMILY_CONFIG:
        raise ValueError(f"Unknown family: {family}")
    rng = random.Random(int(base_seed))
    if family == "p2_rare":
        aux = [rng.uniform(Q1_LO, Q1_HI) for _ in range(N_STATES)]
        aux_name = "q1"
    else:
        aux = [rng.uniform(M_LO, M_HI) for _ in range(N_STATES)]
        aux_name = "m"
        assert len(set(aux)) == N_STATES, f"Non-distinct m_s for seed {base_seed}: {aux}"
    perm0 = [rng.randint(0, 1) for _ in range(N_STATES)]
    perm1 = [rng.randint(0, 1) for _ in range(N_STATES)]
    sig_payload = json.dumps(
        dict(family=family, aux_name=aux_name, aux=[round(x, 12) for x in aux], perm0=perm0, perm1=perm1),
        sort_keys=True,
    )
    base_hash = hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:16]
    rec = dict(
        family=family,
        base_seed=int(base_seed),
        aux_name=aux_name,
        aux=aux,
        perm0=perm0,
        perm1=perm1,
        base_hash=base_hash,
    )
    rec[aux_name] = aux
    return rec


def state_q_pair(family: str, base_params: dict, q: float, s: int) -> tuple[float, float]:
    """Return exact (q1_s, q2_s) equilibrium shares for state s in family."""
    if family == "p2_rare":
        return float(base_params["aux"][s]), float(q)
    if family == "two_sided":
        return float(q), float(q) * float(base_params["aux"][s])
    raise ValueError(f"Unknown family: {family}")


def payoff_matrix(q1: float, q2: float, perm0: int = 0, perm1: int = 0) -> np.ndarray:
    """Exact 2x2 rare-threat payoff matrix M(q1, q2) with exact range == 2.0 and unique NE (q1, q2).

    Accepts 0 < q1 <= 0.50 and 0 < q2 <= 0.50 with at least one strictly < 0.50 so uniform is never NE.
    """
    if not (0.0 < q1 <= 0.50 and 0.0 < q2 <= 0.50 and (q1 < 0.50 or q2 < 0.50)):
        raise ValueError(
            f"Expected 0 < q1 <= 0.50, 0 < q2 <= 0.50, and (q1 < 0.50 or q2 < 0.50), got q1={q1}, q2={q2}"
        )
    s_scale = 2.0 / (1.0 - min(q1, q2))
    a = 1.0
    b = 1.0 - (1.0 - q1) * s_scale
    c = 1.0 - (1.0 - q2) * s_scale
    d = 1.0 - (1.0 - q1 - q2) * s_scale
    M = np.array([[a, b], [c, d]], dtype=np.float64)
    if int(perm0) == 1:
        M = M[[1, 0], :]
    if int(perm1) == 1:
        M = M[:, [1, 0]]
    return M


def analytical_ne_value(q1: float, q2: float) -> float:
    s_scale = 2.0 / (1.0 - min(q1, q2))
    return 1.0 - (1.0 - q1) * (1.0 - q2) * s_scale


def build_th_game(family: str, base_params: dict, q: float, name: str | None = None) -> G.Game:
    """Construct exact 29-node 4-public-state 2x2 tree in th_games."""
    gname = name or game_name(family, base_params["base_seed"], q)
    branches = []
    for s in range(N_STATES):
        q1_s, q2_s = state_q_pair(family, base_params, q, s)
        M = payoff_matrix(q1_s, q2_s, base_params["perm0"][s], base_params["perm1"][s])
        p1_moves = {}
        for a0 in (0, 1):
            p2_moves = {a1: G.End(float(M[a0, a1])) for a1 in (0, 1)}
            p1_moves[a0] = G.Decision(1, f"p2_s{s}", p2_moves)
        branches.append((1.0 / N_STATES, G.Decision(0, f"p1_s{s}", p1_moves)))
    return G.Game.from_tree(G.Chance(branches), name=gname)


def verify_game_lp(g_th: G.Game, family: str, base_params: dict, q: float) -> dict:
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

    q1_targets = []
    q2_targets = []
    expected_val = 0.0
    for s in range(N_STATES):
        q1_s, q2_s = state_q_pair(family, base_params, q, s)
        q1_targets.append(q1_s)
        q2_targets.append(q2_s)
        expected_val += analytical_ne_value(q1_s, q2_s) / N_STATES

    p1_min_shares: list[float] = []
    p2_min_shares: list[float] = []
    p1_errs: list[float] = []
    p2_errs: list[float] = []

    for p, side in enumerate(g_th.side):
        for idx, key in enumerate(side.keys):
            s = int(str(key).split("_s")[1])
            s0 = int(side.start[idx])
            acts = side.acts[idx]
            probs = {int(act): float(sol.sigma[p][s0 + off]) for off, act in enumerate(acts)}
            if p == 0:
                target = q1_targets[s]
                rare_a = int(base_params["perm0"][s])
                err = abs(probs[rare_a] - target)
                assert err <= 1e-12, f"{g_th.name} p1_s{s}: got {probs[rare_a]}, want {target}"
                assert abs(min(probs.values()) - target) <= 1e-12, f"{g_th.name} p1_s{s}: min={min(probs.values())}"
                p1_min_shares.append(min(probs.values()))
                p1_errs.append(err)
            else:
                target = q2_targets[s]
                rare_a = int(base_params["perm1"][s])
                err = abs(probs[rare_a] - target)
                assert err <= 1e-12, f"{g_th.name} p2_s{s}: got {probs[rare_a]}, want {target}"
                assert abs(min(probs.values()) - target) <= 1e-12, f"{g_th.name} p2_s{s}: min={min(probs.values())}"
                p2_min_shares.append(min(probs.values()))
                p2_errs.append(err)

    assert abs(sol.value - expected_val) <= 1e-12, f"{g_th.name}: val={sol.value} != {expected_val}"

    p1_min = float(min(p1_min_shares))
    p2_min = float(min(p2_min_shares))
    expected_least = min(min(q1_targets), min(q2_targets))
    assert abs(float(tr["least_share"]) - expected_least) <= 1e-12, (
        f"{g_th.name}: least_share={tr['least_share']} != {expected_least}"
    )

    if family == "p2_rare":
        assert abs(p2_min - q) <= 1e-12, f"{g_th.name}: p2_min={p2_min} != q={q}"
        if q <= 0.20 + 1e-12:
            assert abs(float(tr["least_share"]) - q) <= 1e-12, (
                f"{g_th.name}: global least_share={tr['least_share']} != q={q}"
            )
    elif family == "two_sided":
        assert abs(p1_min - q) <= 1e-12, f"{g_th.name}: p1_min={p1_min} != q={q}"
        assert max(q2_targets) <= 0.4025 + 1e-12, f"{g_th.name}: max(q2_s)={max(q2_targets)} > 0.4025"
        assert abs(float(tr["least_share"]) - min(q, min(q2_targets))) <= 1e-12, (
            f"{g_th.name}: two_sided least_share={tr['least_share']} != min(q, min_s(q*m_s))"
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
        p1_min_eq_share=p1_min,
        p1_max_eq_share=float(max(p1_min_shares)),
        p1_max_eq_share_err=float(max(p1_errs)),
        p2_min_eq_share=p2_min,
        p2_max_eq_share=float(max(p2_min_shares)),
        p2_max_eq_share_err=float(max(p2_errs)),
        least_share=float(tr["least_share"]),
        coupling_max=float(tr["coupling_max"]),
        coupling_min=float(tr["coupling_min"]),
        uniform_nash_conv=uni_nc,
    )


class DedupFilter:
    """Shared base_seed, base_hash, game-name, and .tree SHA-256 deduplication filter."""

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
        self.sources.append(dict(kind="manifest", path=str(path), n_bases=n_bases, n_games=len(data.get("games", []))))
        return n_bases

    def load_csv(self, path: Path) -> int:
        """Load prior games CSV (e.g. results/th27-games.csv) into the shared dedup filter."""
        if not path.exists():
            raise FileNotFoundError(f"Dedup CSV not found: {path}")
        seen_bases: set[int] = set()
        n_rows = 0
        with open(path, "r", encoding="utf-8", newline="") as f:
            for rec in csv.DictReader(f):
                n_rows += 1
                if rec.get("base_seed"):
                    bs = int(rec["base_seed"])
                    self.base_seeds.add(bs)
                    seen_bases.add(bs)
                if rec.get("base_hash"):
                    self.base_hashes.add(str(rec["base_hash"]).strip())
                if rec.get("game"):
                    self.games.add(str(rec["game"]).strip())
                if rec.get("tree_hash"):
                    self.tree_hashes.add(str(rec["tree_hash"]).strip())
        self.sources.append(dict(kind="csv", path=str(path), n_bases=len(seen_bases), n_games=n_rows))
        return n_rows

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
    th27_csv: Path | None = DEFAULT_TH27_CSV,
    n_bases_per_family: int | None = None,
    seed_overrides: dict[str, tuple[int, int]] | None = None,
    binary: Path = LAB_BIN,
) -> dict:
    assert mode in ("trial", "main"), mode
    target_per_fam = (
        int(n_bases_per_family)
        if n_bases_per_family is not None
        else (N_TRIAL_BASES_PER_FAMILY if mode == "trial" else N_MAIN_BASES_PER_FAMILY)
    )

    dedup = DedupFilter()
    if trial_manifest is not None:
        dedup.load_manifest(trial_manifest)
    if th27_csv is not None:
        dedup.load_csv(th27_csv)

    bin_sha = binary_sha256(binary)
    if bin_sha.lower() != LAB_EXPECTED_SHA256.lower():
        raise RuntimeError(f"Pinned binary SHA-256 mismatch: got {bin_sha}, want {LAB_EXPECTED_SHA256}")

    trees_dir = out_dir / "trees"
    trees_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    bases: list[dict] = []
    games: list[dict] = []
    dup_skipped = 0
    tried_bases = 0

    for family in FAMILIES:
        cfg = FAMILY_CONFIG[family]
        q_levels = cfg["q_levels"]
        if seed_overrides is not None and family in seed_overrides:
            lo, hi = seed_overrides[family]
        elif mode == "trial":
            lo, hi = cfg["trial_seed_start"], cfg["trial_seed_max"]
        else:
            lo, hi = cfg["main_seed_start"], cfg["main_seed_max"]

        fam_bases = 0
        for seed in range(lo, hi + 1):
            if fam_bases >= target_per_fam:
                break
            tried_bases += 1
            bp = draw_base_params(family, seed)
            if dedup.is_dup_base(seed, bp["base_hash"]):
                dup_skipped += 1
                print(
                    f"[DUP ] family={family} base_seed={seed} base_hash={bp['base_hash']} skipped by dedup filter",
                    flush=True,
                )
                continue

            base_idx = fam_bases
            base_games: list[dict] = []
            dup_tree_hit = False

            for q in q_levels:
                gname = game_name(family, seed, q)
                g_th = build_th_game(family, bp, q, name=gname)
                lp = verify_game_lp(g_th, family, bp, q)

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

                rec = dict(
                    family=family,
                    base_idx=base_idx,
                    base_seed=int(seed),
                    base_hash=bp["base_hash"],
                    q=float(q),
                    q_tag=q_tag(q),
                    game=gname,
                    tree_file=tree_path.as_posix(),
                    tree_spec=tspec,
                    tree_hash=thash,
                    nodes=EXPECTED_NODES,
                    terminals=EXPECTED_LEAVES,
                    ni=EXPECTED_NI,
                    aux_name=bp["aux_name"],
                    aux_0=bp["aux"][0],
                    aux_1=bp["aux"][1],
                    aux_2=bp["aux"][2],
                    aux_3=bp["aux"][3],
                    perm0="".join(str(x) for x in bp["perm0"]),
                    perm1="".join(str(x) for x in bp["perm1"]),
                    **lp,
                )
                base_games.append(rec)

            if dup_tree_hit:
                dup_skipped += 1
                for r in base_games:
                    Path(r["tree_file"]).unlink(missing_ok=True)
                continue

            dedup.add_base(seed, bp["base_hash"])
            for r in base_games:
                dedup.add_game(r["game"], r["tree_hash"])

            bases.append(dict(base_idx=base_idx, **bp))
            games.extend(base_games)
            fam_bases += 1
            aux_str = ",".join(f"{x:.3f}" for x in bp["aux"])
            print(
                f"  [{mode}:{family:9s}] base {base_idx}/{target_per_fam - 1} seed={seed} "
                f"{bp['aux_name']}=[{aux_str}] perm0={bp['perm0']} perm1={bp['perm1']} "
                f"lp_nc_max={max(r['lp_nash_conv'] for r in base_games):.2e} (5 q-levels OK)",
                flush=True,
            )

        if fam_bases < target_per_fam:
            raise RuntimeError(f"Only built {fam_bases}/{target_per_fam} bases for {family} in [{lo}, {hi}]")

    elapsed = time.time() - t0
    manifest = dict(
        topic="T29",
        mode=mode,
        binary=str(binary),
        binary_commit=LAB_COMMIT,
        binary_sha256=bin_sha,
        families=list(FAMILIES),
        q_levels_by_family={f: list(FAMILY_CONFIG[f]["q_levels"]) for f in FAMILIES},
        n_bases_per_family=target_per_fam,
        n_bases_total=len(bases),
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
        "family", "base_idx", "base_seed", "base_hash", "q", "q_tag", "game", "tree_hash",
        "nodes", "terminals", "ni", "payoff_low", "payoff_high", "payoff_range",
        "rot", "free0", "free1", "lp_nash_conv", "lp_value", "uniform_nash_conv",
        "p1_min_eq_share", "p1_max_eq_share", "p1_max_eq_share_err",
        "p2_min_eq_share", "p2_max_eq_share", "p2_max_eq_share_err",
        "least_share", "coupling_max", "coupling_min",
        "aux_name", "aux_0", "aux_1", "aux_2", "aux_3", "perm0", "perm1",
    ]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=csv_cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    w.writerows(games)
    atomic_write_text(out_dir / "manifest.csv", buf.getvalue())

    print(
        f"[{mode}] built {len(bases)} bases ({target_per_fam}/family) = {len(games)} exact games in {elapsed:.2f}s "
        f"(dup_skipped={dup_skipped}) -> {manifest_json}",
        flush=True,
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("trial", help="Build 2-base (10-game) trial manifest on 1,204,900 & 1,204,950")
    pt.add_argument("--out", type=Path, default=HOME / "trial")
    pt.add_argument("--manifest", type=Path, default=DEFAULT_TRIAL_MANIFEST)
    pt.add_argument("--th27-csv", type=Path, default=DEFAULT_TH27_CSV)

    pb = sub.add_parser("build", help="Build 16-base (80-game) main manifest on 1,204,000-1,204,799 with shared dedup")
    pb.add_argument("--out", type=Path, default=HOME / "main")
    pb.add_argument("--manifest", type=Path, default=DEFAULT_MAIN_MANIFEST)
    pb.add_argument("--trial-manifest", type=Path, default=DEFAULT_TRIAL_MANIFEST)
    pb.add_argument("--th27-csv", type=Path, default=DEFAULT_TH27_CSV)

    args = ap.parse_args()
    if args.cmd == "trial":
        build_manifest("trial", args.out, args.manifest, trial_manifest=None, th27_csv=args.th27_csv)
    else:
        if not args.trial_manifest.exists():
            raise FileNotFoundError(
                f"T29 dedup discipline requires trial manifest before main build: {args.trial_manifest} not found!"
            )
        build_manifest("main", args.out, args.manifest, trial_manifest=args.trial_manifest, th27_csv=args.th27_csv)


if __name__ == "__main__":
    main()
