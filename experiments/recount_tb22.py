"""Independent standalone recount for Theory Batch 22 (T48, T49, L20).

Does NOT import th48_run.py or th49_run.py. Recomputes sequence-form NashConv,
conditional exploitability cond_expl(t), common01, Kuhn mixture NashConv,
dropped_1e3, paired df=7 geometric-mean log-ratio 95% t-CIs, two-sided p-values,
verdicts (EE1-EE4 at +-10% & +-15% / VV1-VV4 at +-15%), combined R1-R6 rows,
critic diagnostics (v_mse >= 0, |adv_mean|/spread, norm_bites), and secondary
contrasts directly from raw game JSONs and saved float64 policy JSONs under
F:/claude-hdd-scratch/theory/{t48,t49}/main/.
"""

from __future__ import annotations

import csv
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

FLOOR = 1e-17
FLOOR_SENS = 1e-12
W1200_CKPTS = tuple(t for t in range(1, 1201) if t > 960 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 480 and t % 7 == 0)
W300_CKPTS = tuple(t for t in range(1, 301) if t > 240 and t % 7 == 0)
P_TYPE_B = (0.55, 0.25, 0.14, 0.06)

PRIOR_A_CSVS_T48 = [
    "th22-games.csv", "th24-games.csv", "th26-games.csv", "th28-games.csv",
    "th30-games.csv", "th32-a-games.csv", "th35-a-games.csv", "th36-a-games.csv",
    "th37-a-games.csv", "th38-a-games.csv", "th39-a-games.csv", "th40-a-games.csv",
    "th41-a-games.csv", "th42-a-games.csv", "th43-a-games.csv", "th44-a-games.csv",
    "th45-a-games.csv", "th46-a-games.csv", "th47-a-games.csv",
]
PRIOR_B_CSVS_T48 = [
    "th18-games.csv", "th20-games.csv", "th31-games.csv", "th32-b-games.csv",
    "th33-games.csv", "th34-games.csv", "th35-b-games.csv", "th36-b-games.csv",
    "th37-b-games.csv", "th38-b-games.csv", "th39-b-games.csv", "th40-b-games.csv",
    "th41-b-games.csv", "th42-b-games.csv", "th43-b-games.csv", "th44-b-games.csv",
    "th45-b-games.csv", "th46-b-games.csv", "th47-b-games.csv",
]
PRIOR_A_CSVS_T49 = PRIOR_A_CSVS_T48 + ["th48-a-games.csv"]
PRIOR_B_CSVS_T49 = PRIOR_B_CSVS_T48 + ["th48-b-games.csv"]


# ---------------------------------------------------------------------------
# Independent sequence-form NashConv & cond_expl evaluator (pure numpy)
# ---------------------------------------------------------------------------

class SeqFormGame:
    """Minimal standalone sequence-form evaluator built directly from raw game JSON."""

    def __init__(self, raw: dict):
        self.raw = raw
        self.name = raw["game"]
        self.player = np.asarray(raw["player"], dtype=np.int64)
        self.before = np.asarray(raw["before"], dtype=np.int64)
        self.legal = raw["legal"]
        self.NI = len(self.player)
        self.A = int(raw["actions"])
        self.chance = np.asarray(raw["chance"], dtype=np.float64)
        self.value = np.asarray(raw["value"], dtype=np.float64)
        self.own = raw["own"]
        self.L = len(self.value)
        self.low = float(self.value.min())
        self.high = float(self.value.max())
        self.range = self.high - self.low
        self.p_type = tuple(float(x) for x in raw.get("p_type", ()))

        self.n_seq = self.NI * self.A
        self.depth = np.zeros(self.NI, dtype=np.int64)
        changed = True
        while changed:
            changed = False
            for i in range(self.NI):
                b = int(self.before[i])
                if b >= 0:
                    pi = b // self.A
                    if self.depth[i] <= self.depth[pi]:
                        self.depth[i] = self.depth[pi] + 1
                        changed = True
        self.topo_order = np.argsort(self.depth, kind="mergesort")
        self.rev_topo = self.topo_order[::-1]

        self.term_s0 = np.array([int(self.own[l][0][-1]) for l in range(self.L)], dtype=np.int64)
        self.term_s1 = np.array([int(self.own[l][1][-1]) for l in range(self.L)], dtype=np.int64)
        self.cv = self.chance * self.value

    def reach_plans(self, pol: np.ndarray) -> np.ndarray:
        pol = np.asarray(pol, dtype=np.float64)
        assert pol.shape == (self.NI, self.A)
        x = np.zeros(self.n_seq, dtype=np.float64)
        for i in self.topo_order:
            b = int(self.before[i])
            parent_reach = 1.0 if b < 0 else x[b]
            for a in self.legal[i]:
                x[i * self.A + int(a)] = parent_reach * pol[i, int(a)]
        return x

    def eval_br_and_cur(self, pol: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = self.reach_plans(pol)
        g0 = np.bincount(self.term_s0, weights=self.cv * x[self.term_s1], minlength=self.n_seq)
        g1 = np.bincount(self.term_s1, weights=-self.cv * x[self.term_s0], minlength=self.n_seq)

        v_br = np.zeros(self.NI, dtype=np.float64)
        v_cur = np.zeros(self.NI, dtype=np.float64)
        root_br = np.zeros(2, dtype=np.float64)
        root_cur = np.zeros(2, dtype=np.float64)

        child_br = np.zeros(self.n_seq, dtype=np.float64)
        child_cur = np.zeros(self.n_seq, dtype=np.float64)

        for i in self.rev_topo:
            p = int(self.player[i])
            g = g0 if p == 0 else g1
            best = -math.inf
            cur = 0.0
            for a in self.legal[i]:
                s = i * self.A + int(a)
                qb = g[s] + child_br[s]
                qc = g[s] + child_cur[s]
                if qb > best:
                    best = qb
                cur += float(pol[i, int(a)]) * qc
            v_br[i] = best
            v_cur[i] = cur
            b = int(self.before[i])
            if b < 0:
                root_br[p] += best
                root_cur[p] += cur
            else:
                child_br[b] += best
                child_cur[b] += cur

        return v_br, v_cur, root_br, root_cur

    def nash_conv(self, pol: np.ndarray) -> float:
        _, _, root_br, root_cur = self.eval_br_and_cur(pol)
        assert abs(root_cur[0] + root_cur[1]) <= 1e-12, f"Non-zero-sum residual: {root_cur.sum()}"
        return float(root_br[0] + root_br[1]) / self.range

    def cond_expl_by_type(self, pol: np.ndarray) -> list[float]:
        v_br, v_cur, root_br, _ = self.eval_br_and_cur(pol)
        k_types = len(self.p_type)
        roots_p0 = [i for i in range(self.NI) if self.before[i] < 0 and self.player[i] == 0]
        roots_p1 = [i for i in range(self.NI) if self.before[i] < 0 and self.player[i] == 1]
        assert len(roots_p0) == k_types and len(roots_p1) == k_types
        out = []
        for t in range(k_types):
            i0 = roots_p0[t]
            i1 = roots_p1[t]
            g0 = float(v_br[i0] - v_cur[i0]) / self.p_type[t]
            g1 = float(v_br[i1] - v_cur[i1]) / self.p_type[t]
            out.append((g0 + g1) / self.range)
        nc = float(root_br[0] + root_br[1])
        err = abs(sum(self.p_type[t] * out[t] for t in range(k_types)) - nc / self.range)
        assert err <= 1e-12, f"cond_expl invariant err={err}"
        return out

    def avg_pol_by_reach(self, pols: list[np.ndarray], weights: list[float]) -> np.ndarray:
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        x_mix = np.zeros(self.n_seq, dtype=np.float64)
        for pol, wk in zip(pols, w):
            x_mix += wk * self.reach_plans(pol)
        out = np.zeros((self.NI, self.A), dtype=np.float64)
        for i in range(self.NI):
            leg = [int(a) for a in self.legal[i]]
            denom = sum(x_mix[i * self.A + a] for a in leg)
            if denom > 0.0:
                for a in leg:
                    out[i, a] = x_mix[i * self.A + a] / denom
            else:
                for a in leg:
                    out[i, a] = 1.0 / len(leg)
        return out


# ---------------------------------------------------------------------------
# Statistics & Verdicts
# ---------------------------------------------------------------------------

def paired_log_ratio_ci(ln_num: np.ndarray, ln_den: np.ndarray) -> dict:
    ln_num = np.asarray(ln_num, dtype=np.float64)
    ln_den = np.asarray(ln_den, dtype=np.float64)
    d = ln_num - ln_den
    n = int(len(d))
    assert n == 8
    df = n - 1
    mean = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    t_stat = 0.0 if se == 0.0 else mean / se
    p_two = 1.0 if se == 0.0 else float(2.0 * stats.t.sf(abs(t_stat), df))
    t_crit = float(stats.t.ppf(0.975, df))
    return dict(
        n=n, df=df, t_crit=t_crit, t_stat=t_stat,
        log_mean=mean, log_sd=sd, log_se=se,
        ratio=float(math.exp(mean)),
        ci_lo=float(math.exp(mean - t_crit * se)),
        ci_hi=float(math.exp(mean + t_crit * se)),
        wins=int((d < 0.0).sum()),
        p_two_sided=p_two,
    )


def verdict_of(ci: dict, helps: str, hurts: str, lo: float, hi: float) -> str:
    if ci["ci_hi"] < lo:
        return helps
    if ci["ci_lo"] > hi:
        return hurts
    return "UNDECIDED"


def pair_state(v_a: str, v_b: str, helps_a: str, hurts_a: str, helps_b: str, hurts_b: str) -> str:
    ha = (v_a == helps_a)
    hb = (v_b == helps_b)
    ua = (v_a == hurts_a)
    ub = (v_b == hurts_b)
    if (ha or hb) and not (ua or ub):
        return "HELP"
    if (ua or ub) and not (ha or hb):
        return "HURT"
    if (ha or hb) and (ua or ub):
        return "SPLIT"
    return "UND"


def combined_row(s1: str, s2: str) -> str:
    if s1 == "HELP" and s2 in ("HURT", "UND"):
        return "R1"
    if s2 == "HELP" and s1 in ("HURT", "UND"):
        return "R2"
    if s1 == "HURT" and s2 == "HURT":
        return "R3"
    if (s1 == "HURT" and s2 == "UND") or (s1 == "UND" and s2 == "HURT"):
        return "R4"
    if s1 == "SPLIT" or s2 == "SPLIT" or (s1 == "HELP" and s2 == "HELP"):
        return "R5"
    if s1 == "UND" and s2 == "UND":
        return "R6"
    raise ValueError((s1, s2))


# ---------------------------------------------------------------------------
# WL signature dedup check
# ---------------------------------------------------------------------------

def check_dedup_domain(topic: str, domain: str, manifest_path: Path, prior_csvs: list[str],
                       seed_lo: int, seed_hi: int, expected_prior: int) -> dict:
    sys.path.insert(0, str(SCRIPT_DIR))
    import th10_games as T10G
    if domain == "a":
        import th22_games as G22
        build_fn = lambda s: G22.build_th_game(int(s))
    else:
        import th18_games as G18
        build_fn = lambda s: G18.build_th_game(8, int(s), k_types=4, p_type=P_TYPE_B)

    prior_sigs: set[tuple[str, str]] = set()
    prior_seeds: set[int] = set()
    for name in prior_csvs:
        p = RESULTS_DIR / name
        assert p.exists(), f"Missing prior CSV: {p}"
        with open(p, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                s = int(row["seed"])
                prior_seeds.add(s)
                nk, cs = T10G.game_signature(build_fn(s))
                prior_sigs.add((nk, cs))
    assert len(prior_sigs) == expected_prior, f"{topic}-{domain}: expected {expected_prior} prior sigs, got {len(prior_sigs)}"

    trial_path = SCRATCH / topic.lower() / "trial" / f"trial_{domain}_manifest.json"
    trial_sigs: set[tuple[str, str]] = set()
    trial_seeds: set[int] = set()
    if trial_path.exists():
        td = json.loads(trial_path.read_text(encoding="utf-8"))
        for rec in td.get("manifest", []):
            s = int(rec["seed"])
            trial_seeds.add(s)
            nk, cs = T10G.game_signature(build_fn(s))
            trial_sigs.add((nk, cs))

    md = json.loads(manifest_path.read_text(encoding="utf-8"))
    recs = md["manifest"]
    assert len(recs) == 8, f"{topic}-{domain}: expected 8 games, got {len(recs)}"

    main_sigs: set[tuple[str, str]] = set()
    main_seeds: set[int] = set()
    collisions_prior = 0
    collisions_trial = 0
    collisions_self = 0
    out_of_range = 0
    for rec in recs:
        s = int(rec["seed"])
        if not (seed_lo <= s <= seed_hi):
            out_of_range += 1
        nk, cs = T10G.game_signature(build_fn(s))
        sig = (nk, cs)
        if sig in prior_sigs or s in prior_seeds:
            collisions_prior += 1
        if sig in trial_sigs or s in trial_seeds:
            collisions_trial += 1
        if sig in main_sigs or s in main_seeds:
            collisions_self += 1
        main_sigs.add(sig)
        main_seeds.add(s)

    return dict(
        n_games=len(recs),
        n_prior_csvs=len(prior_csvs),
        n_prior_sigs=len(prior_sigs),
        n_trial_sigs=len(trial_sigs),
        out_of_range=out_of_range,
        collisions_prior=collisions_prior,
        collisions_trial=collisions_trial,
        collisions_self=collisions_self,
        seed_min=min(main_seeds),
        seed_max=max(main_seeds),
    )


# ---------------------------------------------------------------------------
# T48 Independent Recount (multi-tracker coupled passive EMA)
# ---------------------------------------------------------------------------

def recount_t48() -> dict:
    tdir = SCRATCH / "t48" / "main"
    ref_sum = json.loads((RESULTS_DIR / "th48-summary.json").read_text(encoding="utf-8"))

    dedup_a = check_dedup_domain("T48", "a", tdir / "main_a_manifest.json", PRIOR_A_CSVS_T48, 1233000, 1233999, 152)
    dedup_b = check_dedup_domain("T48", "b", tdir / "main_b_manifest.json", PRIOR_B_CSVS_T48, 1233000, 1233999, 152)

    sys.path.insert(0, str(SCRIPT_DIR))
    import th_games as G
    import th22_games as G22

    trackers = ("ema_95", "ema_99", "ema_997", "ema_99_late")
    pg_a_ref = pd.read_csv(RESULTS_DIR / "th48-a-per-game.csv")
    ct_a_ref = pd.read_csv(RESULTS_DIR / "th48-a-contrasts.csv")
    order_a = pd.read_csv(RESULTS_DIR / "th48-a-games.csv")["game"].tolist()

    max_nc_err_a = 0.0
    max_mix_err_a = 0.0
    max_d1e3_err_a = 0.0
    max_pg_err_a = 0.0

    rows_a_ref = []
    rows_a_nat = []

    for gname in order_a:
        graw = json.loads((tdir / "games_a" / f"{gname}.json").read_text(encoding="utf-8"))
        sf = SeqFormGame(graw)
        g_th = G22.build_th_game(int(graw["seed"]))
        sol = G.solve(g_th)

        pjson = json.loads((tdir / "runs_a" / f"{gname}_policies.json").read_text(encoding="utf-8"))
        raw_df = pd.read_csv(tdir / "runs_a" / f"{gname}.csv")
        mix_ckpts = [str(c) for c in pjson["mix_ckpts"]]
        mix_w = list(pjson["uniform_weights"])

        # ref_ema99 (all 5 checkpoints)
        aobj = pjson["arms"]["ref_ema99"]
        seeds = sorted(aobj["seeds"].keys())
        assert len(seeds) == 2
        sub_r = raw_df[raw_df["arm"] == "ref_ema99"]

        rec = dict(game=gname)
        for col, cks in [("raw_w1200", W1200_CKPTS), ("raw_w600", W600_CKPTS)]:
            lv = "level"
            rec[f"log_{col}"] = float(sub_r[sub_r["t"].isin(cks)].groupby("train_seed")[lv].apply(
                lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()
            ).mean())
        for tr in trackers:
            lv = f"{tr}_level"
            rec[f"log_{tr}_w1200"] = float(sub_r[sub_r["t"].isin(W1200_CKPTS)].groupby("train_seed")[lv].apply(
                lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()
            ).mean())
            if tr != "ema_99_late":
                rec[f"log_{tr}_w600"] = float(sub_r[sub_r["t"].isin(W600_CKPTS)].groupby("train_seed")[lv].apply(
                    lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()
                ).mean())

        lt600, lt1200, lmix, d1200, dmix = [], [], [], [], []
        etr_t600 = {tr: [] for tr in ("ema_95", "ema_99", "ema_997")}
        etr_t1200 = {tr: [] for tr in trackers}
        etr_mix = {tr: [] for tr in trackers}
        etr_d1200 = {tr: [] for tr in trackers}
        etr_dmix = {tr: [] for tr in trackers}

        for s in seeds:
            sobj = aobj["seeds"][s]
            for ck in ("600", "900", "1000", "1100", "1200"):
                pol = np.asarray(sobj["ckpts"][ck], dtype=np.float64)
                nc = sf.nash_conv(pol)
                max_nc_err_a = max(max_nc_err_a, abs(nc - float(sobj["t29_ckpt_nc"][ck])))
                if ck == "600":
                    lt600.append(math.log(max(nc, FLOOR)))
                if ck == "1200":
                    lt1200.append(math.log(max(nc, FLOOR)))
                    d1200.append(G22.dropped_metrics(g_th, sol, G22.map_t29_to_th_sigma(g_th, pol))["dropped_1e3"])
            mpol = sf.avg_pol_by_reach([np.asarray(sobj["ckpts"][c], dtype=np.float64) for c in mix_ckpts], mix_w)
            mnc = sf.nash_conv(mpol)
            max_mix_err_a = max(max_mix_err_a, abs(mnc - float(sobj["t29_mix_nc"])))
            lmix.append(math.log(max(mnc, FLOOR)))
            dmix.append(G22.dropped_metrics(g_th, sol, G22.map_t29_to_th_sigma(g_th, mpol))["dropped_1e3"])

            for tr in trackers:
                eck_dict = sobj["ema_ckpts"][tr]
                for ck, arr in eck_dict.items():
                    epol = np.asarray(arr, dtype=np.float64)
                    enc = sf.nash_conv(epol)
                    max_nc_err_a = max(max_nc_err_a, abs(enc - float(sobj["t29_ema_ckpt_nc"][tr][ck])))
                    if ck == "600" and tr in etr_t600:
                        etr_t600[tr].append(math.log(max(enc, FLOOR)))
                    if ck == "1200":
                        etr_t1200[tr].append(math.log(max(enc, FLOOR)))
                        etr_d1200[tr].append(G22.dropped_metrics(g_th, sol, G22.map_t29_to_th_sigma(g_th, epol))["dropped_1e3"])
                empol = sf.avg_pol_by_reach([np.asarray(eck_dict[c], dtype=np.float64) for c in mix_ckpts], mix_w)
                emnc = sf.nash_conv(empol)
                max_mix_err_a = max(max_mix_err_a, abs(emnc - float(sobj["t29_ema_mix_nc"][tr])))
                etr_mix[tr].append(math.log(max(emnc, FLOOR)))
                etr_dmix[tr].append(G22.dropped_metrics(g_th, sol, G22.map_t29_to_th_sigma(g_th, empol))["dropped_1e3"])

        rec["log_raw_t600"] = float(np.mean(lt600))
        rec["log_raw_t1200"] = float(np.mean(lt1200))
        rec["log_raw_mix"] = float(np.mean(lmix))
        rec["d1e3_raw_t1200"] = float(np.mean(d1200))
        rec["d1e3_raw_mix"] = float(np.mean(dmix))
        for tr in trackers:
            if tr in etr_t600:
                rec[f"log_{tr}_t600"] = float(np.mean(etr_t600[tr]))
            rec[f"log_{tr}_t1200"] = float(np.mean(etr_t1200[tr]))
            rec[f"log_{tr}_mix"] = float(np.mean(etr_mix[tr]))
            rec[f"d1e3_{tr}_t1200"] = float(np.mean(etr_d1200[tr]))
            rec[f"d1e3_{tr}_mix"] = float(np.mean(etr_dmix[tr]))
        rows_a_ref.append(rec)

        ref_r = pg_a_ref[(pg_a_ref["game"] == gname) & (pg_a_ref["arm"] == "ref_ema99")].iloc[0]
        for k, v in rec.items():
            if k.startswith("log_"):
                max_pg_err_a = max(max_pg_err_a, abs(v - float(ref_r[k])))
            elif k.startswith("d1e3_"):
                max_d1e3_err_a = max(max_d1e3_err_a, abs(v - float(ref_r[k])))

        # every100_ema99
        nobj = pjson["arms"]["every100_ema99"]
        sub_n = raw_df[raw_df["arm"] == "every100_ema99"]
        nrec = dict(
            game=gname,
            log_raw_w1200=float(sub_n[sub_n["t"].isin(W1200_CKPTS)].groupby("train_seed")["level"].apply(
                lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()
            ).mean()),
            log_ema_99_w1200=float(sub_n[sub_n["t"].isin(W1200_CKPTS)].groupby("train_seed")["ema_99_level"].apply(
                lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()
            ).mean()),
        )
        rows_a_nat.append(nrec)
        nat_r = pg_a_ref[(pg_a_ref["game"] == gname) & (pg_a_ref["arm"] == "every100_ema99")].iloc[0]
        for k in ("log_raw_w1200", "log_ema_99_w1200"):
            max_pg_err_a = max(max_pg_err_a, abs(nrec[k] - float(nat_r[k])))

    df_a = pd.DataFrame(rows_a_ref).set_index("game").loc[order_a]
    df_an = pd.DataFrame(rows_a_nat).set_index("game").loc[order_a]

    # Domain B
    pg_b_ref = pd.read_csv(RESULTS_DIR / "th48-b-per-game.csv")
    ct_b_ref = pd.read_csv(RESULTS_DIR / "th48-b-contrasts.csv")
    order_b = pd.read_csv(RESULTS_DIR / "th48-b-games.csv")["game"].tolist()

    max_nc_err_b = 0.0
    max_ce_err_b = 0.0
    max_pg_err_b = 0.0

    rows_b_ref = []
    rows_b_nat = []

    for gname in order_b:
        graw = json.loads((tdir / "games_b" / f"{gname}.json").read_text(encoding="utf-8"))
        sf = SeqFormGame(graw)
        pjson = json.loads((tdir / "runs_b" / f"{gname}_policies.json").read_text(encoding="utf-8"))
        raw_df = pd.read_csv(tdir / "runs_b" / f"{gname}.csv")
        aobj = pjson["arms"]["ref_ema99"]
        seeds = sorted(aobj["seeds"].keys())
        sub_r = raw_df[raw_df["arm"] == "ref_ema99"]

        rec = dict(game=gname)
        for col, cks in [("raw_w600", W600_CKPTS), ("raw_w300", W300_CKPTS)]:
            rec[f"log_{col}"] = float(sub_r[sub_r["t"].isin(cks)].groupby("train_seed")["level"].apply(
                lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()
            ).mean())
        for tr in trackers:
            lv = f"{tr}_level"
            rec[f"log_{tr}_w600"] = float(sub_r[sub_r["t"].isin(W600_CKPTS)].groupby("train_seed")[lv].apply(
                lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()
            ).mean())
            if tr != "ema_99_late":
                rec[f"log_{tr}_w300"] = float(sub_r[sub_r["t"].isin(W300_CKPTS)].groupby("train_seed")[lv].apply(
                    lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()
                ).mean())

        acc = {k: [] for k in (
            "raw_t300", "raw_t600", "ce_t3_raw_t300", "ce_t3_raw_t600", "common01_raw_t300", "common01_raw_t600"
        )}
        for tr in trackers:
            cks = ("600",) if tr == "ema_99_late" else ("300", "600")
            for ck in cks:
                acc[f"{tr}_t{ck}"] = []
                acc[f"ce_t3_{tr}_t{ck}"] = []
                acc[f"common01_{tr}_t{ck}"] = []

        for s in seeds:
            sobj = aobj["seeds"][s]
            for ck in ("300", "600"):
                pol = np.asarray(sobj["ckpts"][ck], dtype=np.float64)
                nc = sf.nash_conv(pol)
                max_nc_err_b = max(max_nc_err_b, abs(nc - float(sobj["t29_ckpt_nc"][ck])))
                ce = sf.cond_expl_by_type(pol)
                c01 = (P_TYPE_B[0] * ce[0] + P_TYPE_B[1] * ce[1]) / (P_TYPE_B[0] + P_TYPE_B[1])
                acc[f"raw_t{ck}"].append(math.log(max(nc, FLOOR)))
                acc[f"ce_t3_raw_t{ck}"].append(math.log(max(ce[3], FLOOR)))
                acc[f"common01_raw_t{ck}"].append(math.log(max(c01, FLOOR)))

            for tr in trackers:
                for ck, arr in sobj["ema_ckpts"][tr].items():
                    epol = np.asarray(arr, dtype=np.float64)
                    enc = sf.nash_conv(epol)
                    max_nc_err_b = max(max_nc_err_b, abs(enc - float(sobj["t29_ema_ckpt_nc"][tr][ck])))
                    ece = sf.cond_expl_by_type(epol)
                    ec01 = (P_TYPE_B[0] * ece[0] + P_TYPE_B[1] * ece[1]) / (P_TYPE_B[0] + P_TYPE_B[1])
                    acc[f"{tr}_t{ck}"].append(math.log(max(enc, FLOOR)))
                    acc[f"ce_t3_{tr}_t{ck}"].append(math.log(max(ece[3], FLOOR)))
                    acc[f"common01_{tr}_t{ck}"].append(math.log(max(ec01, FLOOR)))

        for k, vals in acc.items():
            rec[f"log_{k}"] = float(np.mean(vals))
        rows_b_ref.append(rec)

        ref_r = pg_b_ref[(pg_b_ref["game"] == gname) & (pg_b_ref["arm"] == "ref_ema99")].iloc[0]
        for k, v in rec.items():
            if k.startswith("log_ce_") or k.startswith("log_common01_"):
                max_ce_err_b = max(max_ce_err_b, abs(v - float(ref_r[k])))
            elif k.startswith("log_"):
                max_pg_err_b = max(max_pg_err_b, abs(v - float(ref_r[k])))

        sub_n = raw_df[raw_df["arm"] == "every100_ema99"]
        nrec = dict(
            game=gname,
            log_raw_w600=float(sub_n[sub_n["t"].isin(W600_CKPTS)].groupby("train_seed")["level"].apply(
                lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()
            ).mean()),
            log_ema_99_w600=float(sub_n[sub_n["t"].isin(W600_CKPTS)].groupby("train_seed")["ema_99_level"].apply(
                lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()
            ).mean()),
        )
        rows_b_nat.append(nrec)
        nat_r = pg_b_ref[(pg_b_ref["game"] == gname) & (pg_b_ref["arm"] == "every100_ema99")].iloc[0]
        for k in ("log_raw_w600", "log_ema_99_w600"):
            max_pg_err_b = max(max_pg_err_b, abs(nrec[k] - float(nat_r[k])))

    df_b = pd.DataFrame(rows_b_ref).set_index("game").loc[order_b]
    df_bn = pd.DataFrame(rows_b_nat).set_index("game").loc[order_b]

    # Contrasts
    ee = {
        "EE1": paired_log_ratio_ci(df_a["log_ema_95_w1200"].values, df_a["log_ema_99_w1200"].values),
        "EE2": paired_log_ratio_ci(df_b["log_ema_95_w600"].values, df_b["log_ema_99_w600"].values),
        "EE3": paired_log_ratio_ci(df_a["log_ema_997_w1200"].values, df_a["log_ema_99_w1200"].values),
        "EE4": paired_log_ratio_ci(df_b["log_ema_997_w600"].values, df_b["log_ema_99_w600"].values),
    }

    def eval_ee_row(lo, hi):
        v = {
            "EE1": verdict_of(ee["EE1"], "FAST EMA HELPS A5", "FAST EMA HURTS A5", lo, hi),
            "EE2": verdict_of(ee["EE2"], "FAST EMA HELPS S8", "FAST EMA HURTS S8", lo, hi),
            "EE3": verdict_of(ee["EE3"], "SLOW EMA HELPS A5", "SLOW EMA HURTS A5", lo, hi),
            "EE4": verdict_of(ee["EE4"], "SLOW EMA HURTS S8" if False else "SLOW EMA HELPS S8", "SLOW EMA HURTS S8", lo, hi),
        }
        sf_s = pair_state(v["EE1"], v["EE2"], "FAST EMA HELPS A5", "FAST EMA HURTS A5", "FAST EMA HELPS S8", "FAST EMA HURTS S8")
        ss_s = pair_state(v["EE3"], v["EE4"], "SLOW EMA HELPS A5", "SLOW EMA HURTS A5", "SLOW EMA HELPS S8", "SLOW EMA HURTS S8")
        return v, combined_row(sf_s, ss_s)

    v10, r10 = eval_ee_row(0.90, 1.10)
    v15, r15 = eval_ee_row(0.85, 1.15)

    max_ct_err = 0.0
    for k, df_ref, pfx in [("EE1", ct_a_ref, "EE1_"), ("EE3", ct_a_ref, "EE3_"), ("EE2", ct_b_ref, "EE2_"), ("EE4", ct_b_ref, "EE4_")]:
        row = df_ref[df_ref["key"].str.startswith(pfx)].iloc[0]
        for fld in ("ratio", "ci_lo", "ci_hi", "t_stat", "p_two_sided", "log_mean", "log_sd", "log_se"):
            max_ct_err = max(max_ct_err, abs(ee[k][fld] - float(row[fld])))
        assert ee[k]["wins"] == int(row["wins"])

    sec = {
        "A_ema_99_late_over_ema_99_w1200": paired_log_ratio_ci(df_a["log_ema_99_late_w1200"].values, df_a["log_ema_99_w1200"].values),
        "B_ema_99_late_over_ema_99_w600": paired_log_ratio_ci(df_b["log_ema_99_late_w600"].values, df_b["log_ema_99_w600"].values),
        "A_ema_997_over_ema_95_w1200": paired_log_ratio_ci(df_a["log_ema_997_w1200"].values, df_a["log_ema_95_w1200"].values),
        "B_ema_997_over_ema_95_w600": paired_log_ratio_ci(df_b["log_ema_997_w600"].values, df_b["log_ema_95_w600"].values),
        "A_ref_over_every100_raw_w1200": paired_log_ratio_ci(df_a["log_raw_w1200"].values, df_an["log_raw_w1200"].values),
        "A_ref_over_every100_ema99_w1200": paired_log_ratio_ci(df_a["log_ema_99_w1200"].values, df_an["log_ema_99_w1200"].values),
        "B_ref_over_every100_raw_w600": paired_log_ratio_ci(df_b["log_raw_w600"].values, df_bn["log_raw_w600"].values),
        "B_ref_over_every100_ema99_w600": paired_log_ratio_ci(df_b["log_ema_99_w600"].values, df_bn["log_ema_99_w600"].values),
    }
    for tr in trackers:
        sec[f"A_{tr}_over_raw_w1200"] = paired_log_ratio_ci(df_a[f"log_{tr}_w1200"].values, df_a["log_raw_w1200"].values)
        sec[f"B_{tr}_over_raw_w600"] = paired_log_ratio_ci(df_b[f"log_{tr}_w600"].values, df_b["log_raw_w600"].values)
    for tr in ("ema_95", "ema_997", "ema_99_late"):
        sec[f"B_{tr}_over_ema_99_ce_t3_t600"] = paired_log_ratio_ci(df_b[f"log_ce_t3_{tr}_t600"].values, df_b["log_ce_t3_ema_99_t600"].values)
        sec[f"B_{tr}_over_ema_99_common01_t600"] = paired_log_ratio_ci(df_b[f"log_common01_{tr}_t600"].values, df_b["log_common01_ema_99_t600"].values)

    assert v10 == ref_sum["verdicts"], f"T48 v10 mismatch: {v10} vs {ref_sum['verdicts']}"
    assert r10 == ref_sum["outcome"]["row"], f"T48 r10 mismatch: {r10} vs {ref_sum['outcome']['row']}"
    assert v15 == ref_sum["sens_15pct_verdicts"], f"T48 v15 mismatch"
    assert r15 == ref_sum["sens_15pct_outcome"]["row"], f"T48 r15 mismatch"

    return dict(
        dedup_a=dedup_a, dedup_b=dedup_b,
        max_nc_err_a=max_nc_err_a, max_mix_err_a=max_mix_err_a, max_d1e3_err_a=max_d1e3_err_a, max_pg_err_a=max_pg_err_a,
        max_nc_err_b=max_nc_err_b, max_ce_err_b=max_ce_err_b, max_pg_err_b=max_pg_err_b,
        max_ct_err=max_ct_err,
        ee=ee, v10=v10, r10=r10, v15=v15, r15=r15, sec=sec,
    )


# ---------------------------------------------------------------------------
# T49 Independent Recount (4 single-axis arms)
# ---------------------------------------------------------------------------

def recount_t49() -> dict:
    tdir = SCRATCH / "t49" / "main"
    ref_sum = json.loads((RESULTS_DIR / "th49-summary.json").read_text(encoding="utf-8"))

    dedup_a = check_dedup_domain("T49", "a", tdir / "main_a_manifest.json", PRIOR_A_CSVS_T49, 1234000, 1234999, 160)
    dedup_b = check_dedup_domain("T49", "b", tdir / "main_b_manifest.json", PRIOR_B_CSVS_T49, 1234000, 1234999, 160)

    sys.path.insert(0, str(SCRIPT_DIR))
    import th_games as G
    import th22_games as G22

    arms = ["every100_base", "ema99_base", "ema99_ctr", "ema99_vf20"]
    pg_a_ref = pd.read_csv(RESULTS_DIR / "th49-a-per-game.csv")
    ct_a_ref = pd.read_csv(RESULTS_DIR / "th49-a-contrasts.csv")
    order_a = pd.read_csv(RESULTS_DIR / "th49-a-games.csv")["game"].tolist()

    max_nc_err_a = 0.0
    max_mix_err_a = 0.0
    max_d1e3_err_a = 0.0
    max_pg_err_a = 0.0
    rows_a = []

    for gname in order_a:
        graw = json.loads((tdir / "games_a" / f"{gname}.json").read_text(encoding="utf-8"))
        sf = SeqFormGame(graw)
        g_th = G22.build_th_game(int(graw["seed"]))
        sol = G.solve(g_th)

        pjson = json.loads((tdir / "runs_a" / f"{gname}_policies.json").read_text(encoding="utf-8"))
        raw_df = pd.read_csv(tdir / "runs_a" / f"{gname}.csv")
        raw_df["ema_num"] = pd.to_numeric(raw_df["ema_level"], errors="coerce")
        mix_ckpts = [str(c) for c in pjson["mix_ckpts"]]
        mix_w = list(pjson["uniform_weights"])

        for arm in arms:
            aobj = pjson["arms"][arm]
            seeds = sorted(aobj["seeds"].keys())
            assert len(seeds) == 2

            lt600, let600, lt1200, let1200, lmix, lemix = [], [], [], [], [], []
            d1200, ed1200, dmix, edmix = [], [], [], []
            for s in seeds:
                sobj = aobj["seeds"][s]
                for ck in ("600", "900", "1000", "1100", "1200"):
                    pol = np.asarray(sobj["ckpts"][ck], dtype=np.float64)
                    epol = np.asarray(sobj["ema_ckpts"][ck], dtype=np.float64)
                    nc = sf.nash_conv(pol)
                    enc = sf.nash_conv(epol)
                    max_nc_err_a = max(max_nc_err_a, abs(nc - float(sobj["t29_ckpt_nc"][ck])))
                    max_nc_err_a = max(max_nc_err_a, abs(enc - float(sobj["t29_ema_ckpt_nc"][ck])))
                    if ck == "600":
                        lt600.append(math.log(max(nc, FLOOR)))
                        let600.append(math.log(max(enc, FLOOR)))
                    if ck == "1200":
                        lt1200.append(math.log(max(nc, FLOOR)))
                        let1200.append(math.log(max(enc, FLOOR)))
                        d1200.append(G22.dropped_metrics(g_th, sol, G22.map_t29_to_th_sigma(g_th, pol))["dropped_1e3"])
                        ed1200.append(G22.dropped_metrics(g_th, sol, G22.map_t29_to_th_sigma(g_th, epol))["dropped_1e3"])
                mpol = sf.avg_pol_by_reach([np.asarray(sobj["ckpts"][c], dtype=np.float64) for c in mix_ckpts], mix_w)
                empol = sf.avg_pol_by_reach([np.asarray(sobj["ema_ckpts"][c], dtype=np.float64) for c in mix_ckpts], mix_w)
                mnc = sf.nash_conv(mpol)
                emnc = sf.nash_conv(empol)
                max_mix_err_a = max(max_mix_err_a, abs(mnc - float(sobj["t29_mix_nc"])))
                max_mix_err_a = max(max_mix_err_a, abs(emnc - float(sobj["t29_ema_mix_nc"])))
                lmix.append(math.log(max(mnc, FLOOR)))
                lemix.append(math.log(max(emnc, FLOOR)))
                dmix.append(G22.dropped_metrics(g_th, sol, G22.map_t29_to_th_sigma(g_th, mpol))["dropped_1e3"])
                edmix.append(G22.dropped_metrics(g_th, sol, G22.map_t29_to_th_sigma(g_th, empol))["dropped_1e3"])

            sub_r = raw_df[raw_df["arm"] == arm]
            rec = dict(
                game=gname, arm=arm,
                log_raw_w600=float(sub_r[sub_r["t"].isin(W600_CKPTS)].groupby("train_seed")["level"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean()),
                log_ema_w600=float(sub_r[sub_r["t"].isin(W600_CKPTS)].groupby("train_seed")["ema_num"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean()),
                log_raw_w1200=float(sub_r[sub_r["t"].isin(W1200_CKPTS)].groupby("train_seed")["level"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean()),
                log_ema_w1200=float(sub_r[sub_r["t"].isin(W1200_CKPTS)].groupby("train_seed")["ema_num"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean()),
                log_raw_t600=float(np.mean(lt600)), log_ema_t600=float(np.mean(let600)),
                log_raw_t1200=float(np.mean(lt1200)), log_ema_t1200=float(np.mean(let1200)),
                log_raw_mix=float(np.mean(lmix)), log_ema_mix=float(np.mean(lemix)),
                d1e3_raw_t1200=float(np.mean(d1200)), d1e3_ema_t1200=float(np.mean(ed1200)),
                d1e3_raw_mix=float(np.mean(dmix)), d1e3_ema_mix=float(np.mean(edmix)),
            )
            rows_a.append(rec)
            ref_r = pg_a_ref[(pg_a_ref["game"] == gname) & (pg_a_ref["arm"] == arm)].iloc[0]
            for k, v in rec.items():
                if k.startswith("log_"):
                    max_pg_err_a = max(max_pg_err_a, abs(v - float(ref_r[k])))
                elif k.startswith("d1e3_"):
                    max_d1e3_err_a = max(max_d1e3_err_a, abs(v - float(ref_r[k])))

    df_a = pd.DataFrame(rows_a)
    piv_a = {m: df_a.pivot(index="game", columns="arm", values=m).loc[order_a]
             for m in ("log_raw_w1200", "log_ema_w1200", "log_raw_t1200", "log_ema_t1200", "log_raw_mix", "log_ema_mix")}

    # Domain B
    pg_b_ref = pd.read_csv(RESULTS_DIR / "th49-b-per-game.csv")
    ct_b_ref = pd.read_csv(RESULTS_DIR / "th49-b-contrasts.csv")
    order_b = pd.read_csv(RESULTS_DIR / "th49-b-games.csv")["game"].tolist()

    max_nc_err_b = 0.0
    max_ce_err_b = 0.0
    max_pg_err_b = 0.0
    rows_b = []

    for gname in order_b:
        graw = json.loads((tdir / "games_b" / f"{gname}.json").read_text(encoding="utf-8"))
        sf = SeqFormGame(graw)
        pjson = json.loads((tdir / "runs_b" / f"{gname}_policies.json").read_text(encoding="utf-8"))
        raw_df = pd.read_csv(tdir / "runs_b" / f"{gname}.csv")
        raw_df["ema_num"] = pd.to_numeric(raw_df["ema_level"], errors="coerce")

        for arm in arms:
            aobj = pjson["arms"][arm]
            seeds = sorted(aobj["seeds"].keys())
            assert len(seeds) == 2

            acc = {k: [] for k in (
                "raw_t300", "ema_t300", "raw_t600", "ema_t600",
                "ce_t3_raw_t300", "ce_t3_ema_t300", "ce_t3_raw_t600", "ce_t3_ema_t600",
                "common01_raw_t300", "common01_ema_t300", "common01_raw_t600", "common01_ema_t600",
            )}
            for s in seeds:
                sobj = aobj["seeds"][s]
                for ck in ("300", "600"):
                    pol = np.asarray(sobj["ckpts"][ck], dtype=np.float64)
                    epol = np.asarray(sobj["ema_ckpts"][ck], dtype=np.float64)
                    nc = sf.nash_conv(pol)
                    enc = sf.nash_conv(epol)
                    max_nc_err_b = max(max_nc_err_b, abs(nc - float(sobj["t29_ckpt_nc"][ck])))
                    max_nc_err_b = max(max_nc_err_b, abs(enc - float(sobj["t29_ema_ckpt_nc"][ck])))
                    ce = sf.cond_expl_by_type(pol)
                    ece = sf.cond_expl_by_type(epol)
                    c01 = (P_TYPE_B[0] * ce[0] + P_TYPE_B[1] * ce[1]) / (P_TYPE_B[0] + P_TYPE_B[1])
                    ec01 = (P_TYPE_B[0] * ece[0] + P_TYPE_B[1] * ece[1]) / (P_TYPE_B[0] + P_TYPE_B[1])
                    acc[f"raw_t{ck}"].append(math.log(max(nc, FLOOR)))
                    acc[f"ema_t{ck}"].append(math.log(max(enc, FLOOR)))
                    acc[f"ce_t3_raw_t{ck}"].append(math.log(max(ce[3], FLOOR)))
                    acc[f"ce_t3_ema_t{ck}"].append(math.log(max(ece[3], FLOOR)))
                    acc[f"common01_raw_t{ck}"].append(math.log(max(c01, FLOOR)))
                    acc[f"common01_ema_t{ck}"].append(math.log(max(ec01, FLOOR)))

            sub_r = raw_df[raw_df["arm"] == arm]
            rec = dict(
                game=gname, arm=arm,
                log_raw_w300=float(sub_r[sub_r["t"].isin(W300_CKPTS)].groupby("train_seed")["level"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean()),
                log_ema_w300=float(sub_r[sub_r["t"].isin(W300_CKPTS)].groupby("train_seed")["ema_num"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean()),
                log_raw_w600=float(sub_r[sub_r["t"].isin(W600_CKPTS)].groupby("train_seed")["level"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean()),
                log_ema_w600=float(sub_r[sub_r["t"].isin(W600_CKPTS)].groupby("train_seed")["ema_num"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean()),
            )
            for k, vals in acc.items():
                rec[f"log_{k}"] = float(np.mean(vals))
            rows_b.append(rec)

            ref_r = pg_b_ref[(pg_b_ref["game"] == gname) & (pg_b_ref["arm"] == arm)].iloc[0]
            for k, v in rec.items():
                if k.startswith("log_ce_") or k.startswith("log_common01_"):
                    max_ce_err_b = max(max_ce_err_b, abs(v - float(ref_r[k])))
                elif k.startswith("log_"):
                    max_pg_err_b = max(max_pg_err_b, abs(v - float(ref_r[k])))

    df_b = pd.DataFrame(rows_b)
    piv_b = {m: df_b.pivot(index="game", columns="arm", values=m).loc[order_b]
             for m in ("log_raw_w600", "log_ema_w600", "log_ce_t3_raw_t600", "log_ce_t3_ema_t600",
                       "log_common01_raw_t600", "log_common01_ema_t600")}

    # Critic diagnostics checks from per-game CSVs
    critic_ok = True
    critic_summary = {}
    for dom, pg in [("a", pg_a_ref), ("b", pg_b_ref)]:
        cs = {}
        for arm in arms:
            sub = pg[pg["arm"] == arm]
            vm = sub["v_mse_all"].dropna()
            am = sub["adv_mean_norm_all"].dropna()
            nb = sub["norm_bites"].dropna()
            if arm != "every100_base":
                if not (len(vm) == 8 and (vm >= 0.0).all() and np.isfinite(vm).all()):
                    critic_ok = False
                if not (len(am) == 8 and (am >= 0.0).all() and np.isfinite(am).all()):
                    critic_ok = False
            if not (len(nb) == 8 and (nb >= 0.0).all() and np.isfinite(nb).all()):
                critic_ok = False
            cs[arm] = dict(
                v_mse_min=float(vm.min()) if len(vm) else float("nan"),
                v_mse_mean=float(vm.mean()) if len(vm) else float("nan"),
                adv_mean_norm_mean=float(am.mean()) if len(am) else float("nan"),
                norm_bites_mean=float(nb.mean()) if len(nb) else float("nan"),
            )
        critic_summary[dom] = cs

    # Primary EMA & secondary raw VV1-VV4
    vv_ema = {
        "VV1": paired_log_ratio_ci(piv_a["log_ema_w1200"]["ema99_ctr"].values, piv_a["log_ema_w1200"]["ema99_base"].values),
        "VV2": paired_log_ratio_ci(piv_b["log_ema_w600"]["ema99_ctr"].values, piv_b["log_ema_w600"]["ema99_base"].values),
        "VV3": paired_log_ratio_ci(piv_a["log_ema_w1200"]["ema99_vf20"].values, piv_a["log_ema_w1200"]["ema99_base"].values),
        "VV4": paired_log_ratio_ci(piv_b["log_ema_w600"]["ema99_vf20"].values, piv_b["log_ema_w600"]["ema99_base"].values),
    }
    vv_raw = {
        "VV1": paired_log_ratio_ci(piv_a["log_raw_w1200"]["ema99_ctr"].values, piv_a["log_raw_w1200"]["ema99_base"].values),
        "VV2": paired_log_ratio_ci(piv_b["log_raw_w600"]["ema99_ctr"].values, piv_b["log_raw_w600"]["ema99_base"].values),
        "VV3": paired_log_ratio_ci(piv_a["log_raw_w1200"]["ema99_vf20"].values, piv_a["log_raw_w1200"]["ema99_base"].values),
        "VV4": paired_log_ratio_ci(piv_b["log_raw_w600"]["ema99_vf20"].values, piv_b["log_raw_w600"]["ema99_base"].values),
    }

    def eval_vv(vv_dict):
        v = {
            "VV1": verdict_of(vv_dict["VV1"], "CENTERING HELPS A5", "CENTERING HURTS A5", 0.85, 1.15),
            "VV2": verdict_of(vv_dict["VV2"], "CENTERING HELPS S8", "CENTERING HURTS S8", 0.85, 1.15),
            "VV3": verdict_of(vv_dict["VV3"], "HIGH VF HELPS A5", "HIGH VF HURTS A5", 0.85, 1.15),
            "VV4": verdict_of(vv_dict["VV4"], "HIGH VF HELPS S8", "HIGH VF HURTS S8", 0.85, 1.15),
        }
        sc = pair_state(v["VV1"], v["VV2"], "CENTERING HELPS A5", "CENTERING HURTS A5", "CENTERING HELPS S8", "CENTERING HURTS S8")
        sv = pair_state(v["VV3"], v["VV4"], "HIGH VF HELPS A5", "HIGH VF HURTS A5", "HIGH VF HELPS S8", "HIGH VF HURTS S8")
        return v, combined_row(sc, sv)

    ve, re_row = eval_vv(vv_ema)
    vr, rr_row = eval_vv(vv_raw)

    max_ct_err = 0.0
    for k, df_ref, pfx in [("VV1", ct_a_ref, "VV1_"), ("VV3", ct_a_ref, "VV3_"), ("VV2", ct_b_ref, "VV2_"), ("VV4", ct_b_ref, "VV4_")]:
        row = df_ref[df_ref["key"].str.startswith(pfx)].iloc[0]
        for fld in ("ratio", "ci_lo", "ci_hi", "t_stat", "p_two_sided", "log_mean", "log_sd", "log_se"):
            max_ct_err = max(max_ct_err, abs(vv_ema[k][fld] - float(row[fld])))
        assert vv_ema[k]["wins"] == int(row["wins"])

    sec = {
        "A_ema99_base_over_every100_ema_w1200": paired_log_ratio_ci(piv_a["log_ema_w1200"]["ema99_base"].values, piv_a["log_ema_w1200"]["every100_base"].values),
        "A_ema99_base_over_every100_raw_w1200": paired_log_ratio_ci(piv_a["log_raw_w1200"]["ema99_base"].values, piv_a["log_raw_w1200"]["every100_base"].values),
        "A_ema99_vf20_over_ema99_ctr_ema_w1200": paired_log_ratio_ci(piv_a["log_ema_w1200"]["ema99_vf20"].values, piv_a["log_ema_w1200"]["ema99_ctr"].values),
        "B_ema99_base_over_every100_ema_w600": paired_log_ratio_ci(piv_b["log_ema_w600"]["ema99_base"].values, piv_b["log_ema_w600"]["every100_base"].values),
        "B_ema99_base_over_every100_raw_w600": paired_log_ratio_ci(piv_b["log_raw_w600"]["ema99_base"].values, piv_b["log_raw_w600"]["every100_base"].values),
        "B_ema99_vf20_over_ema99_ctr_ema_w600": paired_log_ratio_ci(piv_b["log_ema_w600"]["ema99_vf20"].values, piv_b["log_ema_w600"]["ema99_ctr"].values),
        "B_ema99_ctr_over_base_ce_t3_ema_t600": paired_log_ratio_ci(piv_b["log_ce_t3_ema_t600"]["ema99_ctr"].values, piv_b["log_ce_t3_ema_t600"]["ema99_base"].values),
        "B_ema99_vf20_over_base_ce_t3_ema_t600": paired_log_ratio_ci(piv_b["log_ce_t3_ema_t600"]["ema99_vf20"].values, piv_b["log_ce_t3_ema_t600"]["ema99_base"].values),
        "B_ema99_ctr_over_base_common01_ema_t600": paired_log_ratio_ci(piv_b["log_common01_ema_t600"]["ema99_ctr"].values, piv_b["log_common01_ema_t600"]["ema99_base"].values),
        "B_ema99_vf20_over_base_common01_ema_t600": paired_log_ratio_ci(piv_b["log_common01_ema_t600"]["ema99_vf20"].values, piv_b["log_common01_ema_t600"]["ema99_base"].values),
    }
    ema_over_raw_a = {a: paired_log_ratio_ci(piv_a["log_ema_w1200"][a].values, piv_a["log_raw_w1200"][a].values) for a in arms}
    ema_over_raw_b = {a: paired_log_ratio_ci(piv_b["log_ema_w600"][a].values, piv_b["log_raw_w600"][a].values) for a in arms}
    d1e3_a = {a: dict(
        raw_t1200=float(df_a[df_a["arm"] == a]["d1e3_raw_t1200"].mean()),
        ema_t1200=float(df_a[df_a["arm"] == a]["d1e3_ema_t1200"].mean()),
        ema_mix=float(df_a[df_a["arm"] == a]["d1e3_ema_mix"].mean()),
    ) for a in arms}

    assert ve == ref_sum["verdicts_ema_primary"], f"T49 ema verdict mismatch"
    assert re_row == ref_sum["outcome_ema_primary"]["row"], f"T49 ema row mismatch"
    assert vr == ref_sum["verdicts_raw_secondary"], f"T49 raw verdict mismatch"
    assert rr_row == ref_sum["outcome_raw_secondary"]["row"], f"T49 raw row mismatch"

    return dict(
        dedup_a=dedup_a, dedup_b=dedup_b,
        max_nc_err_a=max_nc_err_a, max_mix_err_a=max_mix_err_a, max_d1e3_err_a=max_d1e3_err_a, max_pg_err_a=max_pg_err_a,
        max_nc_err_b=max_nc_err_b, max_ce_err_b=max_ce_err_b, max_pg_err_b=max_pg_err_b,
        max_ct_err=max_ct_err,
        vv_ema=vv_ema, vv_raw=vv_raw, ve=ve, re_row=re_row, vr=vr, rr_row=rr_row,
        sec=sec, ema_over_raw_a=ema_over_raw_a, ema_over_raw_b=ema_over_raw_b,
        d1e3_a=d1e3_a, critic_ok=critic_ok, critic_summary=critic_summary,
    )


def check_git_clean_trainers() -> bool:
    r = subprocess.run(
        ["git", "-C", str(LAB_DIR), "diff", "df1d32a..HEAD", "--", "experiments/t29_learn.py", "experiments/t94_trainer.py"],
        capture_output=True, text=True, check=True,
    )
    return r.stdout == ""


def check_lean_static() -> dict:
    r = subprocess.run(["git", "-C", str(LEAN_DIR), "diff", "f9b7ab3..f07669b", "--stat"], capture_output=True, text=True, check=True)
    files_changed = [ln.split("|")[0].strip() for ln in r.stdout.strip().splitlines() if "|" in ln]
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
    thm_t20 = sum(
        1 for ln in (LEAN_DIR / "SrLean" / "StochasticAnchor.lean").read_text(encoding="utf-8").splitlines()
        if re.match(r"^theorem ", ln)
    )
    print_axioms = sum(
        1 for ln in (LEAN_DIR / "verify_axioms.lean").read_text(encoding="utf-8").splitlines()
        if re.match(r"^#print axioms ", ln)
    )
    return dict(
        files_changed=files_changed,
        tiers_1_to_19_untouched=(set(files_changed) == {"SrLean.lean", "SrLean/StochasticAnchor.lean", "verify_axioms.lean"}),
        sorry_hits=sorry_hits,
        axiom_code_hits=axiom_code_hits,
        set_option_hits=opt_hits,
        strict_theorem_all=thm_all,
        strict_theorem_t20=thm_t20,
        print_axioms_count=print_axioms,
    )


def compute_accounting() -> dict:
    caps = {"T48": 0.45, "T49": 0.60, "L20": 0.15, "RT22": 0.05}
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
    out["TOTAL"] = dict(core_s=grand_s, core_hr=grand_s / 3600.0, cap_hr=1.25, within_cap=(grand_s / 3600.0 <= 1.25))
    return out


def fmt_ci(c: dict) -> str:
    return f"{c['ratio']:.4f} [{c['ci_lo']:.4f}, {c['ci_hi']:.4f}] w={c['wins']}/8 p={c['p_two_sided']:.4g}"


def main():
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    log("=== THEORY BATCH 22 INDEPENDENT RECOUNT (RT22) ===")
    trainers_ok = check_git_clean_trainers()
    log(f"Shared trainers untouched (df1d32a..HEAD t29_learn.py, t94_trainer.py): {trainers_ok}")

    t48 = recount_t48()
    log("\n--- T48 (Passive Weight-Averaging Schedule) ---")
    log(f"Dedup A: {t48['dedup_a']}")
    log(f"Dedup B: {t48['dedup_b']}")
    log(f"Max errors A: nc={t48['max_nc_err_a']:.3e} mix={t48['max_mix_err_a']:.3e} d1e3={t48['max_d1e3_err_a']:.3e} pg={t48['max_pg_err_a']:.3e}")
    log(f"Max errors B: nc={t48['max_nc_err_b']:.3e} ce={t48['max_ce_err_b']:.3e} pg={t48['max_pg_err_b']:.3e} ct={t48['max_ct_err']:.3e}")
    for k in ("EE1", "EE2", "EE3", "EE4"):
        log(f"  {k}: {fmt_ci(t48['ee'][k])}  | +-10%: {t48['v10'][k]}  | +-15%: {t48['v15'][k]}")
    log(f"  Outcome (+-10% primary): {t48['r10']} | (+-15% sens): {t48['r15']}")
    for k, v in t48["sec"].items():
        log(f"  sec {k}: {fmt_ci(v)}")

    t49 = recount_t49()
    log("\n--- T49 (Advantage Centering & --vf 2.0) ---")
    log(f"Dedup A: {t49['dedup_a']}")
    log(f"Dedup B: {t49['dedup_b']}")
    log(f"Max errors A: nc={t49['max_nc_err_a']:.3e} mix={t49['max_mix_err_a']:.3e} d1e3={t49['max_d1e3_err_a']:.3e} pg={t49['max_pg_err_a']:.3e}")
    log(f"Max errors B: nc={t49['max_nc_err_b']:.3e} ce={t49['max_ce_err_b']:.3e} pg={t49['max_pg_err_b']:.3e} ct={t49['max_ct_err']:.3e}")
    log(f"Critic diagnostics valid (v_mse>=0, |adv_mean|/spread>=0, norm_bites>=0): {t49['critic_ok']}")
    for dom in ("a", "b"):
        for arm, cs in t49["critic_summary"][dom].items():
            log(f"  critic {dom}/{arm}: v_mse_min={cs['v_mse_min']:.6f} v_mse_mean={cs['v_mse_mean']:.6f} adv_mean_norm={cs['adv_mean_norm_mean']:.6f} norm_bites={cs['norm_bites_mean']:.6f}")
    for k in ("VV1", "VV2", "VV3", "VV4"):
        log(f"  {k} (EMA): {fmt_ci(t49['vv_ema'][k])} -> {t49['ve'][k]}")
        log(f"  {k} (raw): {fmt_ci(t49['vv_raw'][k])} -> {t49['vr'][k]}")
    log(f"  Outcome EMA: {t49['re_row']} | raw: {t49['rr_row']}")
    for k, v in t49["sec"].items():
        log(f"  sec {k}: {fmt_ci(v)}")
    for arm in ("every100_base", "ema99_base", "ema99_ctr", "ema99_vf20"):
        log(f"  ema/raw A {arm}: {fmt_ci(t49['ema_over_raw_a'][arm])}")
        log(f"  ema/raw B {arm}: {fmt_ci(t49['ema_over_raw_b'][arm])}")
        log(f"  d1e3 A {arm}: raw_t1200={t49['d1e3_a'][arm]['raw_t1200']:.6f} ema_t1200={t49['d1e3_a'][arm]['ema_t1200']:.6f} ema_mix={t49['d1e3_a'][arm]['ema_mix']:.6f}")

    lean = check_lean_static()
    log("\n--- L20 (Lean 4 Tier 20 Static Audit) ---")
    log(f"Files changed (f9b7ab3..f07669b): {lean['files_changed']}")
    log(f"Tiers 1-19 untouched: {lean['tiers_1_to_19_untouched']}")
    log(f"sorry_hits={lean['sorry_hits']} axiom_code_hits={lean['axiom_code_hits']} set_option_hits={lean['set_option_hits']}")
    log(f"strict_theorem_all={lean['strict_theorem_all']} (expected 500), strict_theorem_t20={lean['strict_theorem_t20']} (expected 23), print_axioms_count={lean['print_axioms_count']} (expected 510)")

    acct = compute_accounting()
    log("\n--- Compute Accounting (runs.csv) ---")
    for k, v in acct.items():
        if k == "TOTAL":
            log(f"  TOTAL: {v['core_s']:.1f} core-s = {v['core_hr']:.4f} core-hr / {v['cap_hr']:.2f} cap -> within={v['within_cap']}")
        else:
            log(f"  {k}: {v['runs']} runs, {v['core_s']:.1f} core-s = {v['core_hr']:.4f} core-hr / {v['cap_hr']:.2f} cap -> within={v['within_cap']}")

    out_path = RESULTS_DIR / "recount-tb22.txt"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nSaved {out_path}")

    # Strict exit assertions
    assert trainers_ok
    assert t48["dedup_a"]["collisions_prior"] == 0 and t48["dedup_a"]["collisions_trial"] == 0 and t48["dedup_a"]["collisions_self"] == 0 and t48["dedup_a"]["out_of_range"] == 0
    assert t48["dedup_b"]["collisions_prior"] == 0 and t48["dedup_b"]["collisions_trial"] == 0 and t48["dedup_b"]["collisions_self"] == 0 and t48["dedup_b"]["out_of_range"] == 0
    assert t49["dedup_a"]["collisions_prior"] == 0 and t49["dedup_a"]["collisions_trial"] == 0 and t49["dedup_a"]["collisions_self"] == 0 and t49["dedup_a"]["out_of_range"] == 0
    assert t49["dedup_b"]["collisions_prior"] == 0 and t49["dedup_b"]["collisions_trial"] == 0 and t49["dedup_b"]["collisions_self"] == 0 and t49["dedup_b"]["out_of_range"] == 0
    assert t49["critic_ok"]
    assert lean["tiers_1_to_19_untouched"] and lean["sorry_hits"] == 0 and lean["axiom_code_hits"] == 0 and lean["set_option_hits"] == 0
    assert lean["strict_theorem_all"] == 500 and lean["strict_theorem_t20"] == 23
    assert t48["max_nc_err_a"] <= 1e-12 and t48["max_nc_err_b"] <= 1e-12
    assert t49["max_nc_err_a"] <= 1e-12 and t49["max_nc_err_b"] <= 1e-12
    assert t48["max_ct_err"] <= 1e-12 and t49["max_ct_err"] <= 1e-12
    log("ALL ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
