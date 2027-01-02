"""Independent standalone recount for Theory Batch 23 (T58, T59, L21).

Does NOT import any module or function from th58_run.py, th59_run.py,
t29_learn.py, or t94_trainer.py. Recomputes sequence-form half-NashConv,
4-checkpoint reach-weighted plan mixtures, Critique B2 seat-specific die-face
regret decompositions, low_mass_1e3, nc_range_norm, best_ema_nc/argmin_t_ema,
paired df=7 geometric-mean log-ratio 95% t-CIs, two-sided p-values, wins/8,
G1-G3 / D1-D4 verdicts, R1-R6 partition rows, and FLOOR=1e-12 sensitivities
directly from raw game JSONs, saved float64 policy JSONs, and per-game CSVs
under F:/claude-hdd-scratch/theory/{t58,t59}/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_DIR = SCRIPT_DIR.parent
RESULTS_DIR = LAB_DIR / "results"
REPO_ROOT = LAB_DIR.parent.parent
LEAN_DIR = REPO_ROOT / "code" / "sr-lean"
SCRATCH = Path("F:/claude-hdd-scratch/theory")
RUNS_CSV = SCRATCH / "runs.csv"

FLOOR = 1e-9
FLOOR_SENS = 1e-12
BAND_LO = 0.85
BAND_HI = 1.15
MIN_WINS_HELPS = 6
MAX_WINS_HURTS = 2
SAVE_CKPTS = (300, 400, 500, 700, 800, 900, 1000)
MIX_CKPTS = (700, 800, 900, 1000)
MIX_WEIGHTS = (0.25, 0.25, 0.25, 0.25)
LD4_SIDES = 4


# ---------------------------------------------------------------------------
# Pure numpy float64 sequence-form game evaluator
# ---------------------------------------------------------------------------

class IndependentGame:
    """Minimal standalone sequence-form evaluator built directly from raw JSON."""

    def __init__(self, json_path: Path):
        g = json.loads(json_path.read_text(encoding="utf-8"))
        self.raw = g
        self.A = int(g["actions"])
        self.player = np.asarray(g["player"], dtype=np.int64)
        self.NI = len(self.player)
        self.inputs = np.asarray(g["inputs"], dtype=np.float64)
        self.legal = np.zeros((self.NI, self.A), dtype=bool)
        for i, acts in enumerate(g["legal"]):
            self.legal[i, acts] = True
        self.legal_counts = self.legal.sum(axis=1)
        self.choice_mask = self.legal_counts > 1
        self.chance = np.asarray(g["chance"], dtype=np.float64)
        self.value = np.asarray(g["value"], dtype=np.float64)
        self.own = g["own"]
        self.L = len(self.value)
        self.v_min = float(self.value.min())
        self.v_max = float(self.value.max())
        self.v_range = self.v_max - self.v_min

        self.steps = max(len(o) for leaf in self.own for o in leaf)
        sentinel = self.A * self.NI
        rows = [leaf[p] + [sentinel] * (self.steps - len(leaf[p])) for p in (0, 1) for leaf in self.own]
        self.slots = np.asarray(rows, dtype=np.int64)
        self.valid = self.slots < sentinel
        self.last = [
            np.asarray([leaf[p][-1] if leaf[p] else sentinel for leaf in self.own], dtype=np.int64)
            for p in (0, 1)
        ]
        self.before_raw = np.asarray(g["before"], dtype=np.int64)
        self.before = np.asarray([b if b >= 0 else sentinel for b in self.before_raw], dtype=np.int64)

        depth = [0] * self.NI
        for i in range(self.NI):
            b, d = int(self.before_raw[i]), 0
            while b >= 0:
                b, d = int(self.before_raw[b // self.A]), d + 1
            depth[i] = d
        self.levels = [
            np.asarray([i for i in range(self.NI) if depth[i] == d], dtype=np.int64)
            for d in range(max(depth) + 1)
        ]

    def plan(self, policy: np.ndarray) -> np.ndarray:
        x = np.zeros(self.NI * self.A + 1, dtype=np.float64)
        x[-1] = 1.0
        ar = np.arange(self.A, dtype=np.int64)
        for level in self.levels:
            idx = level[:, None] * self.A + ar[None, :]
            x[idx] = x[self.before[level]][:, None] * policy[level]
        return x

    def policy_from_plan(self, x: np.ndarray) -> np.ndarray:
        mat = x[:-1].reshape(self.NI, self.A)
        tot = mat.sum(axis=1, keepdims=True)
        unif = self.legal.astype(np.float64) / self.legal_counts[:, None]
        return np.where(tot > 0.0, mat / np.maximum(tot, 1e-300), unif)

    def mix_policies(self, policies: list[np.ndarray], weights: tuple[float, ...]) -> np.ndarray:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        x_mix = np.zeros(self.NI * self.A + 1, dtype=np.float64)
        for pol, wk in zip(policies, w):
            x_mix += wk * self.plan(pol)
        return self.policy_from_plan(x_mix)

    def nash_conv(self, policy: np.ndarray) -> float:
        """Half-NashConv = 0.5 * (BR0(pi1) + BR1(pi0))."""
        x = self.plan(policy)
        total = 0.0
        for p in (0, 1):
            g_arr = np.zeros(self.NI * self.A + 1, dtype=np.float64)
            pay = (self.value if p == 0 else -self.value) * self.chance * x[self.last[1 - p]]
            np.add.at(g_arr, self.last[p], pay)
            for level in reversed(self.levels):
                mine = level[self.player[level] == p]
                if len(mine) == 0:
                    continue
                vals = np.where(self.legal[mine], g_arr[:-1].reshape(self.NI, self.A)[mine], -math.inf).max(axis=1)
                np.add.at(g_arr, self.before[mine], vals)
            total += float(g_arr[-1])
        return total / 2.0

    def low_mass_1e3(self, policy: np.ndarray) -> float:
        cm = self.choice_mask
        return float(np.mean(policy[cm][self.legal[cm]] < 1e-3))

    def b2_die_regret(self, policy: np.ndarray, sides: int = LD4_SIDES) -> dict:
        """Exact seat-specific own-hand regret decomposition for Liar's Dice-4."""
        die_bits = self.inputs[:, 1 : 1 + sides]
        assert np.all(np.isin(die_bits, (0.0, 1.0)))
        assert np.all(np.abs(die_bits.sum(axis=1) - 1.0) == 0.0)
        assert np.all(self.inputs[:, 0] == self.player)
        inf_die = die_bits.argmax(axis=1).astype(np.int64)

        leaf_dice = np.empty((2, self.L), dtype=np.int64)
        for ell, leaf in enumerate(self.own):
            for p in (0, 1):
                first_inf = int(leaf[p][0]) // self.A
                assert self.player[first_inf] == p
                leaf_dice[p, ell] = inf_die[first_inf]

        csum = float(self.chance.sum())
        priors = np.zeros((2, sides), dtype=np.float64)
        for p in (0, 1):
            for d in range(sides):
                priors[p, d] = float(self.chance[leaf_dice[p] == d].sum()) / csum
            assert abs(priors[p].sum() - 1.0) <= 1e-12
            assert np.all(priors[p] > 0.0)

        d_rare = [int(np.argmin(priors[p])) for p in (0, 1)]
        d_comm = [int(np.argmax(priors[p])) for p in (0, 1)]

        x = self.plan(policy)
        reg = np.zeros((2, sides), dtype=np.float64)
        for p in (0, 1):
            pay = (self.value if p == 0 else -self.value) * self.chance * x[self.last[1 - p]]
            g_br = np.zeros(self.NI * self.A + 1, dtype=np.float64)
            g_ev = np.zeros(self.NI * self.A + 1, dtype=np.float64)
            np.add.at(g_br, self.last[p], pay)
            np.add.at(g_ev, self.last[p], pay)
            for level in reversed(self.levels):
                mine = level[self.player[level] == p]
                if len(mine) == 0:
                    continue
                br_vals = np.where(self.legal[mine], g_br[:-1].reshape(self.NI, self.A)[mine], -math.inf).max(axis=1)
                ev_vals = np.sum(
                    np.where(self.legal[mine], g_ev[:-1].reshape(self.NI, self.A)[mine] * policy[mine], 0.0),
                    axis=1,
                )
                is_root = self.before_raw[mine] < 0
                non_root = mine[~is_root]
                if len(non_root) > 0:
                    np.add.at(g_br, self.before[non_root], br_vals[~is_root])
                    np.add.at(g_ev, self.before[non_root], ev_vals[~is_root])
                if np.any(is_root):
                    roots = mine[is_root]
                    r_br = br_vals[is_root]
                    r_ev = ev_vals[is_root]
                    for d in range(sides):
                        md = inf_die[roots] == d
                        if np.any(md):
                            reg[p, d] += float(np.sum(r_br[md] - r_ev[md]))

        nc_ref = self.nash_conv(policy)
        parity_err = abs(0.5 * float(reg.sum()) - nc_ref)
        assert parity_err <= 1e-14, f"B2 parity err={parity_err:.3e} > 1e-14"
        assert np.all(reg >= -1e-13), f"Negative regret: {reg}"

        ece_rare = 0.5 * float(reg[0, d_rare[0]] + reg[1, d_rare[1]])
        ce_rare = 0.5 * float(reg[0, d_rare[0]] / priors[0, d_rare[0]] + reg[1, d_rare[1]] / priors[1, d_rare[1]])
        ece_common = 0.5 * float(reg[0, d_comm[0]] + reg[1, d_comm[1]])
        ce_common = 0.5 * float(reg[0, d_comm[0]] / priors[0, d_comm[0]] + reg[1, d_comm[1]] / priors[1, d_comm[1]])
        return dict(
            parity_err=parity_err,
            priors=priors,
            d_rare=d_rare,
            d_comm=d_comm,
            ece_rare=ece_rare,
            ce_rare=ce_rare,
            ece_common=ece_common,
            ce_common=ce_common,
        )


# ---------------------------------------------------------------------------
# Statistics & Verdicts
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scan_prior_seeds(prefix_exclude: str, seed_regex: str, lo: int, hi: int) -> list[int]:
    pat = re.compile(seed_regex)
    hits: set[int] = set()
    for p in sorted(RESULTS_DIR.glob("*.csv")):
        if p.name.startswith(prefix_exclude):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for m in pat.findall(txt):
            v = int(m)
            if lo <= v <= hi:
                hits.add(v)
    return sorted(hits)


def paired_log_ratio_ci(ln_num: np.ndarray, ln_den: np.ndarray) -> dict:
    d = np.asarray(ln_num, dtype=np.float64) - np.asarray(ln_den, dtype=np.float64)
    n = int(len(d))
    assert n == 8
    df = n - 1
    t_crit = float(stats.t.ppf(0.975, df))
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    t_stat = 0.0 if se == 0.0 else mean / se
    p_two = 1.0 if se == 0.0 else float(2.0 * stats.t.sf(abs(t_stat), df))
    return dict(
        n=n, df=df, t_crit=t_crit, t_stat=t_stat,
        log_mean=mean, log_sd=sd, log_se=se,
        ratio=float(math.exp(mean)),
        ci_lo=float(math.exp(mean - t_crit * se)),
        ci_hi=float(math.exp(mean + t_crit * se)),
        wins=int((d < 0.0).sum()),
        p_two_sided=p_two,
    )


def verdict_of(ci: dict) -> str:
    if ci["ci_hi"] < BAND_LO and ci["wins"] >= MIN_WINS_HELPS:
        return "HELPS"
    if ci["ci_lo"] > BAND_HI and ci["wins"] <= MAX_WINS_HURTS:
        return "HURTS"
    return "UNDECIDED"


def r_row_t58(g1: str, g2: str, g3: str) -> str:
    if g1 == "HURTS":
        return "R4"
    if g1 == "UNDECIDED":
        return "R6" if (g2 == "UNDECIDED" and g3 == "UNDECIDED") else "R5"
    if g2 == "UNDECIDED" and g3 == "UNDECIDED":
        return "R2"
    if (g2 == "HELPS" or g3 == "HELPS") and g2 != "HURTS" and g3 != "HURTS":
        return "R1"
    if (g2 == "HELPS" and g3 == "HURTS") or (g2 == "HURTS" and g3 == "HELPS"):
        return "R3a"
    return "R3b"


def r_row_t59(d1: str, d2: str, d3: str) -> str:
    if d1 == "HELPS" and d2 == "HELPS":
        return "R1"
    if (d1 == "HELPS" and d2 == "UNDECIDED") or (d2 == "HELPS" and d1 == "UNDECIDED"):
        return "R2"
    if (d1 == "HELPS" and d2 == "HURTS") or (d1 == "HURTS" and d2 == "HELPS"):
        return "R3a"
    if d1 != "HELPS" and d2 != "HELPS" and (d1 == "HURTS" or d2 == "HURTS"):
        return "R3b"
    if d1 == "UNDECIDED" and d2 == "UNDECIDED" and d3 == "HELPS":
        return "R4"
    if d1 == "UNDECIDED" and d2 == "UNDECIDED" and d3 == "HURTS":
        return "R5"
    return "R6"


def max_dict_err(rec: dict, ref: dict, fields: tuple[str, ...]) -> float:
    m = 0.0
    for f in fields:
        m = max(m, abs(float(rec[f]) - float(ref[f])))
    return m


# ---------------------------------------------------------------------------
# Item 1: Git checks
# ---------------------------------------------------------------------------

def check_git_untouched() -> dict:
    r_lab = subprocess.run(
        ["git", "-C", str(LAB_DIR), "diff", "f468e2f..HEAD", "--", "experiments/t29_learn.py", "experiments/t94_trainer.py"],
        capture_output=True, text=True, check=True,
    )
    r_lean = subprocess.run(
        ["git", "-C", str(LEAN_DIR), "diff", "f07669b..HEAD", "--name-only"],
        capture_output=True, text=True, check=True,
    )
    lean_files = sorted(ln.strip() for ln in r_lean.stdout.splitlines() if ln.strip())
    expected_lean = sorted(["SrLean.lean", "SrLean/GameTree.lean", "verify_axioms.lean"])
    return dict(
        trainers_empty=(r_lab.stdout == ""),
        lean_files=lean_files,
        lean_only_t21=(lean_files == expected_lean),
    )


# ---------------------------------------------------------------------------
# Item 2: T58 Independent Recount (Goofspiel-4)
# ---------------------------------------------------------------------------

def recount_t58() -> dict:
    ref_sum = json.loads((RESULTS_DIR / "th58-summary.json").read_text(encoding="utf-8"))
    ref_csv = list(csv.DictReader((RESULTS_DIR / "th58-summary.csv").open(encoding="utf-8")))
    main_mf = list(csv.DictReader((SCRATCH / "t58" / "main" / "main_manifest.csv").open(encoding="utf-8")))
    trial_mf = list(csv.DictReader((SCRATCH / "t58" / "trial" / "trial_manifest.csv").open(encoding="utf-8")))

    all_rows = main_mf + trial_mf
    assert len(main_mf) == 8 and len(trial_mf) == 1
    prior_hits = scan_prior_seeds("th58-", r"(?<![.\d])(1236\d{3})(?![.\d])", 1236000, 1236999)

    shas = set()
    seeds_main = [int(r["game_seed"]) for r in main_mf]
    seeds_trial = [int(r["game_seed"]) for r in trial_mf]
    shape_ok = True
    valid_sym_ok = True
    for r in all_rows:
        jp = Path(r["json_path"])
        s = sha256_file(jp)
        assert s == r["sha256"], f"T58 SHA mismatch on {jp.name}"
        shas.add(s)
        gd = IndependentGame(jp)
        choice_ni = int(gd.choice_mask.sum())
        if not (gd.NI == 738 and choice_ni == 162 and gd.A == 4 and gd.L == 576):
            shape_ok = False
        if not bool(np.array_equal(gd.valid[:gd.L], gd.valid[gd.L:])):
            valid_sym_ok = False

    arms = ("every100_kl", "ema99_kl", "ema99_rnad_split", "ema99_rnad_pure")
    order_games = [r["game"] for r in main_mf]

    max_nc_err = 0.0
    max_mix_err = 0.0
    max_csv_err = 0.0
    pg_rows = []

    for r in main_mf:
        gname = r["game"]
        gd = IndependentGame(Path(r["json_path"]))
        pjson = json.loads((SCRATCH / "t58" / "main" / "runs" / f"{gname}_policies.json").read_text(encoding="utf-8"))
        raw_df = pd.read_csv(SCRATCH / "t58" / "main" / "runs" / f"{gname}.csv")
        raw_df["level_num"] = pd.to_numeric(raw_df["level"], errors="coerce")
        raw_df["ema_num"] = pd.to_numeric(raw_df["ema_level"], errors="coerce")

        for arm in arms:
            aobj = pjson["arms"][arm]
            tseeds = sorted(aobj["seeds"].keys())
            assert len(tseeds) == 2
            sub_arm = raw_df[raw_df["arm"] == arm]

            for ts in tseeds:
                sobj = aobj["seeds"][ts]
                sub_s = sub_arm[sub_arm["train_seed"].astype(str) == str(ts)].sort_values("t")
                sub_ema200 = sub_s[(sub_s["t"] >= 200) & sub_s["ema_num"].notna()]
                best_idx = sub_ema200["ema_num"].idxmin()
                best_ema_nc = float(sub_ema200.loc[best_idx, "ema_num"])
                argmin_t = int(sub_ema200.loc[best_idx, "t"])

                ck_nc = {}
                eck_nc = {}
                ck_pols = {}
                eck_pols = {}
                for ck in SAVE_CKPTS:
                    pol = np.asarray(sobj["ckpts"][str(ck)], dtype=np.float64)
                    epol = np.asarray(sobj["ema_ckpts"][str(ck)], dtype=np.float64)
                    ck_pols[ck] = pol
                    eck_pols[ck] = epol
                    nc = gd.nash_conv(pol)
                    enc = gd.nash_conv(epol)
                    ck_nc[ck] = nc
                    eck_nc[ck] = enc
                    max_nc_err = max(max_nc_err, abs(nc - float(sobj["t29_ckpt_nc"][str(ck)])))
                    max_nc_err = max(max_nc_err, abs(enc - float(sobj["t29_ema_ckpt_nc"][str(ck)])))

                r1000 = sub_s[sub_s["t"] == 1000].iloc[0]
                csv_raw_1000 = float(r1000["level_num"])
                csv_ema_1000 = float(r1000["ema_num"])
                max_csv_err = max(max_csv_err, abs(ck_nc[1000] - csv_raw_1000))
                max_csv_err = max(max_csv_err, abs(eck_nc[1000] - csv_ema_1000))

                mpol = gd.mix_policies([ck_pols[c] for c in MIX_CKPTS], MIX_WEIGHTS)
                empol = gd.mix_policies([eck_pols[c] for c in MIX_CKPTS], MIX_WEIGHTS)
                mnc = gd.nash_conv(mpol)
                emnc = gd.nash_conv(empol)
                max_mix_err = max(max_mix_err, abs(mnc - float(sobj["t29_mix_nc"])))
                max_mix_err = max(max_mix_err, abs(emnc - float(sobj["t29_ema_mix_nc"])))

                rec = dict(
                    game=gname, arm=arm, train_seed=int(ts),
                    raw_t1000=csv_raw_1000, ema_t1000=csv_ema_1000,
                    json_raw_t1000=ck_nc[1000], json_ema_t1000=eck_nc[1000],
                    raw_t400=ck_nc[400], ema_t400=eck_nc[400],
                    best_ema_nc=best_ema_nc, argmin_t_ema=argmin_t,
                    raw_mix=mnc, ema_mix=emnc,
                    nc_range_norm_raw_t1000=2.0 * ck_nc[1000] / gd.v_range,
                    nc_range_norm_ema_t1000=2.0 * eck_nc[1000] / gd.v_range,
                    low_mass_1e3_raw_t1000=gd.low_mass_1e3(ck_pols[1000]),
                    low_mass_1e3_ema_t1000=gd.low_mass_1e3(eck_pols[1000]),
                    low_mass_1e3_ema_mix=gd.low_mass_1e3(empol),
                    log_raw_t1000=math.log(max(csv_raw_1000, FLOOR)),
                    log_ema_t1000=math.log(max(csv_ema_1000, FLOOR)),
                    log_json_raw_t1000=math.log(max(ck_nc[1000], FLOOR)),
                    log_json_ema_t1000=math.log(max(eck_nc[1000], FLOOR)),
                    log_ema_t400=math.log(max(eck_nc[400], FLOOR)),
                    log_best_ema=math.log(max(best_ema_nc, FLOOR)),
                    log_ema_t1000_f12=math.log(max(csv_ema_1000, FLOOR_SENS)),
                    log_best_ema_f12=math.log(max(best_ema_nc, FLOOR_SENS)),
                    log_raw_mix=math.log(max(mnc, FLOOR)),
                    log_ema_mix=math.log(max(emnc, FLOOR)),
                )
                for ck in SAVE_CKPTS:
                    if ck == 1000:
                        continue
                    rec[f"log_ema_t{ck}"] = math.log(max(eck_nc[ck], FLOOR))
                    rec[f"log_raw_t{ck}"] = math.log(max(ck_nc[ck], FLOOR))
                pg_rows.append(rec)

    df = pd.DataFrame(pg_rows)
    df_ga = df.groupby(["game", "arm"], as_index=False).mean(numeric_only=True)

    def piv(col: str) -> pd.DataFrame:
        return df_ga.pivot(index="game", columns="arm", values=col).loc[order_games]

    # Arm summary comparison
    max_arm_err = 0.0
    arm_check = {}
    for arm in arms:
        sa = df_ga[df_ga["arm"] == arm]
        ref_a = ref_sum["arm_summary"][arm]
        got = dict(
            gm_ema_t1000=math.exp(float(sa["log_ema_t1000"].mean())),
            gm_raw_t1000=math.exp(float(sa["log_raw_t1000"].mean())),
            gm_best_ema_nc=math.exp(float(sa["log_best_ema"].mean())),
            mean_argmin_t_ema=float(sa["argmin_t_ema"].mean()),
            gm_ema_mix=math.exp(float(sa["log_ema_mix"].mean())),
            gm_raw_mix=math.exp(float(sa["log_raw_mix"].mean())),
            mean_nc_range_norm_ema_t1000=float(sa["nc_range_norm_ema_t1000"].mean()),
            mean_nc_range_norm_raw_t1000=float(sa["nc_range_norm_raw_t1000"].mean()),
            mean_low_mass_1e3_raw_t1000=float(sa["low_mass_1e3_raw_t1000"].mean()),
            mean_low_mass_1e3_ema_t1000=float(sa["low_mass_1e3_ema_t1000"].mean()),
            mean_low_mass_1e3_ema_mix=float(sa["low_mass_1e3_ema_mix"].mean()),
        )
        max_arm_err = max(max_arm_err, max_dict_err(got, ref_a, tuple(got.keys())))
        got["gm_ema_t400"] = math.exp(float(sa["log_ema_t400"].mean()))
        max_arm_err = max(max_arm_err, abs(got["gm_ema_t400"] - float(ref_a["traj_gm_ema"]["400"])))
        arm_check[arm] = got

    # Contrasts & verdicts
    p_ema = piv("log_ema_t1000")
    p_raw = piv("log_raw_t1000")
    p_best = piv("log_best_ema")
    p_ema_f12 = piv("log_ema_t1000_f12")
    p_best_f12 = piv("log_best_ema_f12")
    p_emix = piv("log_ema_mix")
    p_rmix = piv("log_raw_mix")

    prim = (("G1", "ema99_kl", "every100_kl"), ("G2", "ema99_rnad_pure", "ema99_kl"), ("G3", "ema99_rnad_split", "ema99_kl"))
    ci_fields = ("t_stat", "log_mean", "log_sd", "log_se", "ratio", "ci_lo", "ci_hi", "p_two_sided")
    max_ct_err = 0.0
    max_f12_diff = 0.0

    verdicts_t1000 = {}
    verdicts_best = {}
    contrasts_out = {}

    for gid, na, da in prim:
        k_t = f"{gid}_{na}_over_{da}_ema_t1000"
        c_t = paired_log_ratio_ci(p_ema[na].values, p_ema[da].values)
        c_t["verdict"] = verdict_of(c_t)
        verdicts_t1000[gid] = c_t["verdict"]
        contrasts_out[k_t] = c_t
        max_ct_err = max(max_ct_err, max_dict_err(c_t, ref_sum["contrasts"][k_t], ci_fields))
        assert c_t["wins"] == ref_sum["contrasts"][k_t]["wins"]
        assert c_t["verdict"] == ref_sum["contrasts"][k_t]["verdict"]

        k_b = f"{gid}_{na}_over_{da}_best_ema_nc"
        c_b = paired_log_ratio_ci(p_best[na].values, p_best[da].values)
        c_b["verdict"] = verdict_of(c_b)
        verdicts_best[gid] = c_b["verdict"]
        contrasts_out[k_b] = c_b
        max_ct_err = max(max_ct_err, max_dict_err(c_b, ref_sum["contrasts"][k_b], ci_fields))
        assert c_b["wins"] == ref_sum["contrasts"][k_b]["wins"]
        assert c_b["verdict"] == ref_sum["contrasts"][k_b]["verdict"]

        # 4-ckpt mix
        k_em = f"{gid}_{na}_over_{da}_ema_mix"
        c_em = paired_log_ratio_ci(p_emix[na].values, p_emix[da].values)
        contrasts_out[k_em] = c_em
        max_ct_err = max(max_ct_err, max_dict_err(c_em, ref_sum["contrasts"][k_em], ci_fields))
        assert c_em["wins"] == ref_sum["contrasts"][k_em]["wins"]

        k_rm = f"{gid}_{na}_over_{da}_raw_mix"
        c_rm = paired_log_ratio_ci(p_rmix[na].values, p_rmix[da].values)
        contrasts_out[k_rm] = c_rm
        max_ct_err = max(max_ct_err, max_dict_err(c_rm, ref_sum["contrasts"][k_rm], ci_fields))
        assert c_rm["wins"] == ref_sum["contrasts"][k_rm]["wins"]

        # FLOOR=1e-12 sensitivity
        c_tf = paired_log_ratio_ci(p_ema_f12[na].values, p_ema_f12[da].values)
        c_bf = paired_log_ratio_ci(p_best_f12[na].values, p_best_f12[da].values)
        max_f12_diff = max(max_f12_diff, abs(c_tf["ratio"] - c_t["ratio"]), abs(c_bf["ratio"] - c_b["ratio"]))
        max_ct_err = max(max_ct_err, max_dict_err(c_tf, ref_sum["contrasts"][f"{k_t}_f12"], ci_fields))
        max_ct_err = max(max_ct_err, max_dict_err(c_bf, ref_sum["contrasts"][f"{k_b}_f12"], ci_fields))

        # raw t=1000 & ema t=400
        k_r = f"{na}_over_{da}_raw_t1000"
        c_r = paired_log_ratio_ci(p_raw[na].values, p_raw[da].values)
        max_ct_err = max(max_ct_err, max_dict_err(c_r, ref_sum["contrasts"][k_r], ci_fields))
        k_4 = f"{gid}_{na}_over_{da}_ema_t400"
        p4 = piv("log_ema_t400")
        c_4 = paired_log_ratio_ci(p4[na].values, p4[da].values)
        contrasts_out[k_4] = c_4
        max_ct_err = max(max_ct_err, max_dict_err(c_4, ref_sum["contrasts"][k_4], ci_fields))

    # Cross-check summary CSV rows for recomputed keys
    max_sum_csv_err = 0.0
    csv_by_key = {row["key"]: row for row in ref_csv}
    for k, c in contrasts_out.items():
        if k in csv_by_key:
            rr = csv_by_key[k]
            max_sum_csv_err = max(
                max_sum_csv_err,
                abs(c["ratio"] - float(rr["ratio"])),
                abs(c["ci_lo"] - float(rr["ci_lo"])),
                abs(c["ci_hi"] - float(rr["ci_hi"])),
                abs(c["p_two_sided"] - float(rr["p_two_sided"])),
            )
            assert c["wins"] == int(rr["wins"])
            if "verdict" in c:
                assert c["verdict"] == rr["verdict"]

    row_t1000 = r_row_t58(verdicts_t1000["G1"], verdicts_t1000["G2"], verdicts_t1000["G3"])
    assert row_t1000 == ref_sum["combined_outcome"]["row"]
    assert verdicts_t1000 == ref_sum["primary_verdicts_t1000"]
    assert verdicts_best == ref_sum["best_pass_verdicts"]

    return dict(
        seeds_main=seeds_main,
        seeds_trial=seeds_trial,
        prior_hits=prior_hits,
        unique_shas=len(shas),
        shape_ok=shape_ok,
        valid_sym_ok=valid_sym_ok,
        max_nc_err=max_nc_err,
        max_mix_err=max_mix_err,
        max_csv_err=max_csv_err,
        max_arm_err=max_arm_err,
        max_ct_err=max_ct_err,
        max_sum_csv_err=max_sum_csv_err,
        max_f12_diff=max_f12_diff,
        arm_check=arm_check,
        verdicts_t1000=verdicts_t1000,
        verdicts_best=verdicts_best,
        row_t1000=row_t1000,
        contrasts=contrasts_out,
    )


# ---------------------------------------------------------------------------
# Item 3: T59 Independent Recount (Liar's Dice-4)
# ---------------------------------------------------------------------------

def recount_t59() -> dict:
    ref_sum = json.loads((RESULTS_DIR / "th59-summary.json").read_text(encoding="utf-8"))
    ref_csv = list(csv.DictReader((RESULTS_DIR / "th59-summary.csv").open(encoding="utf-8")))
    main_mf = list(csv.DictReader((SCRATCH / "t59" / "main" / "main_manifest.csv").open(encoding="utf-8")))
    trial_mf = list(csv.DictReader((SCRATCH / "t59" / "trial" / "trial_manifest.csv").open(encoding="utf-8")))

    all_rows = main_mf + trial_mf
    assert len(main_mf) == 8 and len(trial_mf) == 1
    prior_hits = scan_prior_seeds("th59-", r"(?<![.\d])(1237\d{3})(?![.\d])", 1237000, 1237999)

    shas = set()
    seeds_main = [int(r["game_seed"]) for r in main_mf]
    seeds_trial = [int(r["game_seed"]) for r in trial_mf]
    shape_ok = True
    chance_ok = True
    range_ok = True
    for r in all_rows:
        jp = Path(r["json_path"])
        s = sha256_file(jp)
        assert s == r["sha256"], f"T59 SHA mismatch on {jp.name}"
        shas.add(s)
        gd = IndependentGame(jp)
        choice_ni = int(gd.choice_mask.sum())
        if not (gd.NI == 1024 and choice_ni == 512 and gd.A == 9 and gd.L == 4080):
            shape_ok = False
        if abs(float(gd.chance.sum()) - 255.0) > 1e-12:
            chance_ok = False
        if abs(gd.v_range - 2.0) > 1e-12:
            range_ok = False

    arms = ("every100_a10", "ema99_a10", "every100_a25", "ema99_a25")
    order_games = [r["game"] for r in main_mf]

    max_nc_err = 0.0
    max_mix_err = 0.0
    max_csv_err = 0.0
    max_b2_err = 0.0
    pg_rows = []

    for r in main_mf:
        gname = r["game"]
        gd = IndependentGame(Path(r["json_path"]))
        pjson = json.loads((SCRATCH / "t59" / "main" / "runs" / f"{gname}_policies.json").read_text(encoding="utf-8"))
        raw_df = pd.read_csv(SCRATCH / "t59" / "main" / "runs" / f"{gname}.csv")
        raw_df["level_num"] = pd.to_numeric(raw_df["level"], errors="coerce")
        raw_df["ema_num"] = pd.to_numeric(raw_df["ema_level"], errors="coerce")

        for arm in arms:
            aobj = pjson["arms"][arm]
            tseeds = sorted(aobj["seeds"].keys())
            assert len(tseeds) == 2
            sub_arm = raw_df[raw_df["arm"] == arm]

            for ts in tseeds:
                sobj = aobj["seeds"][ts]
                sub_s = sub_arm[sub_arm["train_seed"].astype(str) == str(ts)].sort_values("t")
                sub_ema200 = sub_s[(sub_s["t"] >= 200) & sub_s["ema_num"].notna()]
                best_idx = sub_ema200["ema_num"].idxmin()
                best_ema_nc = float(sub_ema200.loc[best_idx, "ema_num"])
                argmin_t = int(sub_ema200.loc[best_idx, "t"])

                ck_nc = {}
                eck_nc = {}
                ck_pols = {}
                eck_pols = {}
                for ck in SAVE_CKPTS:
                    pol = np.asarray(sobj["ckpts"][str(ck)], dtype=np.float64)
                    epol = np.asarray(sobj["ema_ckpts"][str(ck)], dtype=np.float64)
                    ck_pols[ck] = pol
                    eck_pols[ck] = epol
                    nc = gd.nash_conv(pol)
                    enc = gd.nash_conv(epol)
                    ck_nc[ck] = nc
                    eck_nc[ck] = enc
                    max_nc_err = max(max_nc_err, abs(nc - float(sobj["t29_ckpt_nc"][str(ck)])))
                    max_nc_err = max(max_nc_err, abs(enc - float(sobj["t29_ema_ckpt_nc"][str(ck)])))

                r1000 = sub_s[sub_s["t"] == 1000].iloc[0]
                csv_raw_1000 = float(r1000["level_num"])
                csv_ema_1000 = float(r1000["ema_num"])
                max_csv_err = max(max_csv_err, abs(ck_nc[1000] - csv_raw_1000))
                max_csv_err = max(max_csv_err, abs(eck_nc[1000] - csv_ema_1000))

                mpol = gd.mix_policies([ck_pols[c] for c in MIX_CKPTS], MIX_WEIGHTS)
                empol = gd.mix_policies([eck_pols[c] for c in MIX_CKPTS], MIX_WEIGHTS)
                mnc = gd.nash_conv(mpol)
                emnc = gd.nash_conv(empol)
                max_mix_err = max(max_mix_err, abs(mnc - float(sobj["t29_mix_nc"])))
                max_mix_err = max(max_mix_err, abs(emnc - float(sobj["t29_ema_mix_nc"])))

                b2_ema = gd.b2_die_regret(eck_pols[1000])
                b2_raw = gd.b2_die_regret(ck_pols[1000])
                max_b2_err = max(max_b2_err, b2_ema["parity_err"], b2_raw["parity_err"])

                pg_rows.append(dict(
                    game=gname, arm=arm, train_seed=int(ts),
                    raw_t1000=csv_raw_1000, ema_t1000=csv_ema_1000,
                    json_raw_t1000=ck_nc[1000], json_ema_t1000=eck_nc[1000],
                    best_ema_nc=best_ema_nc, argmin_t_ema=argmin_t,
                    raw_mix=mnc, ema_mix=emnc,
                    low_mass_1e3_raw_t1000=gd.low_mass_1e3(ck_pols[1000]),
                    low_mass_1e3_ema_t1000=gd.low_mass_1e3(eck_pols[1000]),
                    low_mass_1e3_ema_mix=gd.low_mass_1e3(empol),
                    log_raw_t1000=math.log(max(csv_raw_1000, FLOOR)),
                    log_ema_t1000=math.log(max(csv_ema_1000, FLOOR)),
                    log_best_ema=math.log(max(best_ema_nc, FLOOR)),
                    log_ema_t1000_f12=math.log(max(csv_ema_1000, FLOOR_SENS)),
                    log_best_ema_f12=math.log(max(best_ema_nc, FLOOR_SENS)),
                    log_raw_mix=math.log(max(mnc, FLOOR)),
                    log_ema_mix=math.log(max(emnc, FLOOR)),
                    log_ece_rare_ema=math.log(max(b2_ema["ece_rare"], FLOOR)),
                    log_ce_rare_ema=math.log(max(b2_ema["ce_rare"], FLOOR)),
                    log_ece_common_ema=math.log(max(b2_ema["ece_common"], FLOOR)),
                    log_ce_common_ema=math.log(max(b2_ema["ce_common"], FLOOR)),
                ))

    df = pd.DataFrame(pg_rows)
    df_ga = df.groupby(["game", "arm"], as_index=False).mean(numeric_only=True)

    def piv(col: str) -> pd.DataFrame:
        return df_ga.pivot(index="game", columns="arm", values=col).loc[order_games]

    max_arm_err = 0.0
    arm_check = {}
    for arm in arms:
        sa = df_ga[df_ga["arm"] == arm]
        ref_a = ref_sum["arm_summary"][arm]
        got = dict(
            gm_ema_t1000=math.exp(float(sa["log_ema_t1000"].mean())),
            gm_raw_t1000=math.exp(float(sa["log_raw_t1000"].mean())),
            gm_best_ema_nc=math.exp(float(sa["log_best_ema"].mean())),
            mean_argmin_t_ema=float(sa["argmin_t_ema"].mean()),
            gm_ema_mix=math.exp(float(sa["log_ema_mix"].mean())),
            gm_raw_mix=math.exp(float(sa["log_raw_mix"].mean())),
            gm_ece_rare_ema=math.exp(float(sa["log_ece_rare_ema"].mean())),
            gm_ce_rare_ema=math.exp(float(sa["log_ce_rare_ema"].mean())),
            gm_ece_common_ema=math.exp(float(sa["log_ece_common_ema"].mean())),
            gm_ce_common_ema=math.exp(float(sa["log_ce_common_ema"].mean())),
            mean_low_mass_1e3_raw_t1000=float(sa["low_mass_1e3_raw_t1000"].mean()),
            mean_low_mass_1e3_ema_t1000=float(sa["low_mass_1e3_ema_t1000"].mean()),
            mean_low_mass_1e3_ema_mix=float(sa["low_mass_1e3_ema_mix"].mean()),
        )
        max_arm_err = max(max_arm_err, max_dict_err(got, ref_a, tuple(got.keys())))
        arm_check[arm] = got

    p_ema = piv("log_ema_t1000")
    p_raw = piv("log_raw_t1000")
    p_best = piv("log_best_ema")
    p_ema_f12 = piv("log_ema_t1000_f12")
    p_best_f12 = piv("log_best_ema_f12")
    p_emix = piv("log_ema_mix")
    p_rmix = piv("log_raw_mix")

    prim = (("D1", "ema99_a10", "every100_a10"), ("D2", "ema99_a25", "every100_a25"), ("D3", "ema99_a25", "ema99_a10"))
    ci_fields = ("t_stat", "log_mean", "log_sd", "log_se", "ratio", "ci_lo", "ci_hi", "p_two_sided")
    max_ct_err = 0.0
    max_f12_diff = 0.0
    verdicts_t1000 = {}
    verdicts_best = {}
    contrasts_out = {}

    for did, na, da in prim:
        k_t = f"{did}_{na}_over_{da}_ema_t1000"
        c_t = paired_log_ratio_ci(p_ema[na].values, p_ema[da].values)
        c_t["verdict"] = verdict_of(c_t)
        verdicts_t1000[did] = c_t["verdict"]
        contrasts_out[k_t] = c_t
        max_ct_err = max(max_ct_err, max_dict_err(c_t, ref_sum["contrasts"][k_t], ci_fields))
        assert c_t["wins"] == ref_sum["contrasts"][k_t]["wins"]
        assert c_t["verdict"] == ref_sum["contrasts"][k_t]["verdict"]

        k_b = f"{did}_{na}_over_{da}_best_ema_nc"
        c_b = paired_log_ratio_ci(p_best[na].values, p_best[da].values)
        c_b["verdict"] = verdict_of(c_b)
        verdicts_best[did] = c_b["verdict"]
        contrasts_out[k_b] = c_b
        max_ct_err = max(max_ct_err, max_dict_err(c_b, ref_sum["contrasts"][k_b], ci_fields))
        assert c_b["wins"] == ref_sum["contrasts"][k_b]["wins"]
        assert c_b["verdict"] == ref_sum["contrasts"][k_b]["verdict"]

        # FLOOR=1e-12
        c_tf = paired_log_ratio_ci(p_ema_f12[na].values, p_ema_f12[da].values)
        c_bf = paired_log_ratio_ci(p_best_f12[na].values, p_best_f12[da].values)
        max_f12_diff = max(max_f12_diff, abs(c_tf["ratio"] - c_t["ratio"]), abs(c_bf["ratio"] - c_b["ratio"]))
        max_ct_err = max(max_ct_err, max_dict_err(c_tf, ref_sum["contrasts"][f"{k_t}_f12"], ci_fields))
        max_ct_err = max(max_ct_err, max_dict_err(c_bf, ref_sum["contrasts"][f"{k_b}_f12"], ci_fields))

        # Mix & raw
        k_em = f"{did}_{na}_over_{da}_ema_mix"
        c_em = paired_log_ratio_ci(p_emix[na].values, p_emix[da].values)
        contrasts_out[k_em] = c_em
        max_ct_err = max(max_ct_err, max_dict_err(c_em, ref_sum["contrasts"][k_em], ci_fields))
        k_rm = f"{did}_{na}_over_{da}_raw_mix"
        c_rm = paired_log_ratio_ci(p_rmix[na].values, p_rmix[da].values)
        contrasts_out[k_rm] = c_rm
        max_ct_err = max(max_ct_err, max_dict_err(c_rm, ref_sum["contrasts"][k_rm], ci_fields))
        k_r = f"{did}_{na}_over_{da}_raw_t1000"
        c_r = paired_log_ratio_ci(p_raw[na].values, p_raw[da].values)
        contrasts_out[k_r] = c_r
        max_ct_err = max(max_ct_err, max_dict_err(c_r, ref_sum["contrasts"][k_r], ci_fields))

    # D4 interaction
    d4_t = paired_log_ratio_ci(
        (p_ema["ema99_a25"] - p_ema["every100_a25"]).values,
        (p_ema["ema99_a10"] - p_ema["every100_a10"]).values,
    )
    d4_t["verdict"] = verdict_of(d4_t)
    verdicts_t1000["D4"] = d4_t["verdict"]
    contrasts_out["D4_interaction_ema_t1000"] = d4_t
    max_ct_err = max(max_ct_err, max_dict_err(d4_t, ref_sum["contrasts"]["D4_interaction_ema_t1000"], ci_fields))

    d4_b = paired_log_ratio_ci(
        (p_best["ema99_a25"] - p_best["every100_a25"]).values,
        (p_best["ema99_a10"] - p_best["every100_a10"]).values,
    )
    d4_b["verdict"] = verdict_of(d4_b)
    verdicts_best["D4"] = d4_b["verdict"]
    contrasts_out["D4_interaction_best_ema_nc"] = d4_b
    max_ct_err = max(max_ct_err, max_dict_err(d4_b, ref_sum["contrasts"]["D4_interaction_best_ema_nc"], ci_fields))

    # Die-face regret contrasts (D1-D3)
    for col in ("log_ece_rare_ema", "log_ce_rare_ema", "log_ece_common_ema", "log_ce_common_ema"):
        pv = piv(col)
        metric = col[len("log_"):]
        for did, na, da in prim:
            key = f"{did}_{na}_over_{da}_{metric}"
            c = paired_log_ratio_ci(pv[na].values, pv[da].values)
            contrasts_out[key] = c
            max_ct_err = max(max_ct_err, max_dict_err(c, ref_sum["contrasts"][key], ci_fields))
            assert c["wins"] == ref_sum["contrasts"][key]["wins"]

    # Cross-check summary CSV
    max_sum_csv_err = 0.0
    csv_by_key = {row["key"]: row for row in ref_csv}
    for k, c in contrasts_out.items():
        if k in csv_by_key:
            rr = csv_by_key[k]
            max_sum_csv_err = max(
                max_sum_csv_err,
                abs(c["ratio"] - float(rr["ratio"])),
                abs(c["ci_lo"] - float(rr["ci_lo"])),
                abs(c["ci_hi"] - float(rr["ci_hi"])),
                abs(c["p_two_sided"] - float(rr["p_two_sided"])),
            )
            assert c["wins"] == int(rr["wins"])
            if "verdict" in c:
                assert c["verdict"] == rr["verdict"]

    row_t1000 = r_row_t59(verdicts_t1000["D1"], verdicts_t1000["D2"], verdicts_t1000["D3"])
    assert row_t1000 == ref_sum["combined_outcome"]["row"]
    assert verdicts_t1000 == ref_sum["primary_verdicts_t1000"]
    assert verdicts_best == ref_sum["best_pass_verdicts"]

    return dict(
        seeds_main=seeds_main,
        seeds_trial=seeds_trial,
        prior_hits=prior_hits,
        unique_shas=len(shas),
        shape_ok=shape_ok,
        chance_ok=chance_ok,
        range_ok=range_ok,
        max_nc_err=max_nc_err,
        max_mix_err=max_mix_err,
        max_csv_err=max_csv_err,
        max_b2_err=max_b2_err,
        max_arm_err=max_arm_err,
        max_ct_err=max_ct_err,
        max_sum_csv_err=max_sum_csv_err,
        max_f12_diff=max_f12_diff,
        arm_check=arm_check,
        verdicts_t1000=verdicts_t1000,
        verdicts_best=verdicts_best,
        row_t1000=row_t1000,
        contrasts=contrasts_out,
    )


# ---------------------------------------------------------------------------
# Item 4: L21 static audit (Lean 4 Tier 21)
# ---------------------------------------------------------------------------

def check_lean_static() -> dict:
    sr_files = sorted((LEAN_DIR / "SrLean").glob("*.lean"))
    audit_files = sr_files + [LEAN_DIR / "SrLean.lean", LEAN_DIR / "verify_axioms.lean"]

    sorry_hits = 0
    axiom_code_hits = 0
    opt_hits = 0
    for p in audit_files:
        for ln in p.read_text(encoding="utf-8").splitlines():
            if re.search(r"\bsorry\b", ln):
                sorry_hits += 1
            if re.search(r"^\s*(?:private\s+|noncomputable\s+)*axiom\b", ln):
                axiom_code_hits += 1
            if "set_option" in ln:
                opt_hits += 1

    thm_all = sum(
        sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if re.match(r"^theorem ", ln))
        for p in sr_files
    )
    thm_t21 = sum(
        1 for ln in (LEAN_DIR / "SrLean" / "GameTree.lean").read_text(encoding="utf-8").splitlines()
        if re.match(r"^theorem ", ln)
    )
    print_axioms = sum(
        1 for ln in (LEAN_DIR / "verify_axioms.lean").read_text(encoding="utf-8").splitlines()
        if re.match(r"^#print axioms ", ln)
    )
    return dict(
        sorry_hits=sorry_hits,
        axiom_code_hits=axiom_code_hits,
        set_option_hits=opt_hits,
        strict_theorem_all=thm_all,
        strict_theorem_t21=thm_t21,
        print_axioms_count=print_axioms,
    )


# ---------------------------------------------------------------------------
# Item 5: Compute accounting
# ---------------------------------------------------------------------------

def compute_accounting() -> dict:
    caps = {"T58": 0.75, "T59": 1.15, "L21": 0.15, "RT23": 0.05}
    totals = {k: 0.0 for k in caps}
    counts = {k: 0 for k in caps}
    with open(RUNS_CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            who = r.get("who", "")
            if who in totals:
                totals[who] += float(r["core_s"])
                counts[who] += 1
    out = {}
    grand_s = 0.0
    for k, cap in caps.items():
        cs = totals[k]
        hr = cs / 3600.0
        grand_s += cs
        out[k] = dict(runs=counts[k], core_s=cs, core_hr=hr, cap_hr=cap, within_cap=(hr <= cap))
    out["TOTAL"] = dict(core_s=grand_s, core_hr=grand_s / 3600.0, cap_hr=2.10, within_cap=(grand_s / 3600.0 <= 2.10))
    return out


def fmt_ci(c: dict) -> str:
    v = f" -> {c['verdict']}" if "verdict" in c else ""
    return f"{c['ratio']:.6f} [{c['ci_lo']:.6f}, {c['ci_hi']:.6f}] w={c['wins']}/8 p={c['p_two_sided']:.4g}{v}"


def main() -> None:
    lines: list[str] = []

    def log(s: str = "") -> None:
        print(s, flush=True)
        lines.append(s)

    log("=== THEORY BATCH 23 INDEPENDENT RECOUNT (RT23) ===")

    # 1. Git checks
    gchk = check_git_untouched()
    log(f"\n[1] Shared trainers untouched (f468e2f..HEAD t29_learn.py, t94_trainer.py): {gchk['trainers_empty']}")
    log(f"[1] sr-lean diff (f07669b..HEAD --name-only): {gchk['lean_files']} -> only_t21={gchk['lean_only_t21']}")

    # 2. T58
    t58 = recount_t58()
    log("\n[2] --- T58 (Goofspiel-4, lab @ a59ee84) ---")
    log(f"  main_seeds={t58['seeds_main']} trial_seeds={t58['seeds_trial']}")
    log(f"  prior_csv_hits={t58['prior_hits']} unique_shas={t58['unique_shas']}/9 shape_ok={t58['shape_ok']} valid_sym_ok={t58['valid_sym_ok']}")
    log(f"  max_nc_err={t58['max_nc_err']:.3e} max_mix_err={t58['max_mix_err']:.3e} max_csv_err={t58['max_csv_err']:.3e}")
    log(f"  max_arm_err={t58['max_arm_err']:.3e} max_ct_err={t58['max_ct_err']:.3e} max_sum_csv_err={t58['max_sum_csv_err']:.3e} max_f12_diff={t58['max_f12_diff']:.3e}")
    log(f"  verdicts_t1000={t58['verdicts_t1000']} -> row={t58['row_t1000']}")
    log(f"  verdicts_best={t58['verdicts_best']}")
    for k, c in t58["contrasts"].items():
        log(f"  {k}: {fmt_ci(c)}")

    # 3. T59
    t59 = recount_t59()
    log("\n[3] --- T59 (Liar's Dice-4, lab @ 3da5746) ---")
    log(f"  main_seeds={t59['seeds_main']} trial_seeds={t59['seeds_trial']}")
    log(f"  prior_csv_hits={t59['prior_hits']} unique_shas={t59['unique_shas']}/9 shape_ok={t59['shape_ok']} chance_ok={t59['chance_ok']} range_ok={t59['range_ok']}")
    log(f"  max_nc_err={t59['max_nc_err']:.3e} max_mix_err={t59['max_mix_err']:.3e} max_csv_err={t59['max_csv_err']:.3e} max_b2_err={t59['max_b2_err']:.3e}")
    log(f"  max_arm_err={t59['max_arm_err']:.3e} max_ct_err={t59['max_ct_err']:.3e} max_sum_csv_err={t59['max_sum_csv_err']:.3e} max_f12_diff={t59['max_f12_diff']:.3e}")
    log(f"  verdicts_t1000={t59['verdicts_t1000']} -> row={t59['row_t1000']}")
    log(f"  verdicts_best={t59['verdicts_best']}")
    for k, c in t59["contrasts"].items():
        log(f"  {k}: {fmt_ci(c)}")

    # 4. L21
    lean = check_lean_static()
    log("\n[4] --- L21 (Lean 4 Tier 21 Static Audit, sr-lean @ 5a26359) ---")
    log(f"  sorry_hits={lean['sorry_hits']} axiom_code_hits={lean['axiom_code_hits']} set_option_hits={lean['set_option_hits']}")
    log(f"  strict_theorem_all={lean['strict_theorem_all']} (expected 524), strict_theorem_t21={lean['strict_theorem_t21']} (expected 24), print_axioms_count={lean['print_axioms_count']} (expected 26: all_axioms_check + tier21_axioms_check + 24 T21 thms; all_axioms_check bundles 534)")

    # 5. Compute accounting (in-script snapshot prior to this RT23 run completing)
    acct = compute_accounting()
    log("\n[5] --- Compute Accounting (runs.csv in-script snapshot) ---")
    for k, v in acct.items():
        if k == "TOTAL":
            log(f"  TOTAL: {v['core_s']:.3f} core-s = {v['core_hr']:.4f} core-hr / {v['cap_hr']:.2f} cap -> within={v['within_cap']}")
        else:
            log(f"  {k}: {v['runs']} runs, {v['core_s']:.3f} core-s = {v['core_hr']:.4f} core-hr / {v['cap_hr']:.2f} cap -> within={v['within_cap']}")

    out_path = RESULTS_DIR / "recount-tb23.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nSaved {out_path}")

    # Strict assertions
    assert gchk["trainers_empty"] and gchk["lean_only_t21"]
    assert t58["seeds_main"] == list(range(1236000, 1236008)) and t58["seeds_trial"] == [1236900]
    assert t58["prior_hits"] == [] and t58["unique_shas"] == 9 and t58["shape_ok"] and t58["valid_sym_ok"]
    assert t58["max_nc_err"] <= 1e-12 and t58["max_mix_err"] <= 1e-12 and t58["max_arm_err"] <= 1e-12 and t58["max_ct_err"] <= 1e-12
    assert t58["max_sum_csv_err"] <= 1e-7
    assert t59["seeds_main"] == list(range(1237000, 1237008)) and t59["seeds_trial"] == [1237900]
    assert t59["prior_hits"] == [] and t59["unique_shas"] == 9 and t59["shape_ok"] and t59["chance_ok"] and t59["range_ok"]
    assert t59["max_nc_err"] <= 1e-12 and t59["max_mix_err"] <= 1e-12 and t59["max_b2_err"] <= 1e-14 and t59["max_arm_err"] <= 1e-12 and t59["max_ct_err"] <= 1e-12
    assert t59["max_sum_csv_err"] <= 1e-7
    assert lean["sorry_hits"] == 0 and lean["axiom_code_hits"] == 0 and lean["set_option_hits"] == 0
    assert lean["strict_theorem_all"] == 524 and lean["strict_theorem_t21"] == 24 and lean["print_axioms_count"] == 26
    assert all(v["within_cap"] for v in acct.values())
    log("ALL ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
