"""Independent standalone recount for Theory Batch 21 (T46, T47, L19).

Does NOT import th46_run.py or th47_run.py. Recomputes sequence-form NashConv,
conditional exploitability cond_expl(t), common01, Kuhn mixture NashConv,
dropped_1e3, paired df=7 geometric-mean log-ratio 95% t-CIs, two-sided p-values,
verdicts (RR1-RR4 / SS1-SS4), combined R1-R6 rows, Domain B per-game spread
Pearson/Spearman correlations, and secondary diagnostics directly from raw game
JSONs and saved float64 policy JSONs under F:/claude-hdd-scratch/theory/{t46,t47}/main/.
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
T_CRIT_DF7 = float(stats.t.ppf(0.975, 7))
W1200_CKPTS = tuple(t for t in range(1, 1201) if t > 960 and t % 7 == 0)
W600_CKPTS = tuple(t for t in range(1, 601) if t > 480 and t % 7 == 0)
W300_CKPTS = tuple(t for t in range(1, 301) if t > 240 and t % 7 == 0)
P_TYPE_B = (0.55, 0.25, 0.14, 0.06)

PRIOR_A_CSVS_T46 = [
    "th22-games.csv", "th24-games.csv", "th26-games.csv", "th28-games.csv",
    "th30-games.csv", "th32-a-games.csv", "th35-a-games.csv", "th36-a-games.csv",
    "th37-a-games.csv", "th38-a-games.csv", "th39-a-games.csv", "th40-a-games.csv",
    "th41-a-games.csv", "th42-a-games.csv", "th43-a-games.csv", "th44-a-games.csv",
    "th45-a-games.csv",
]
PRIOR_B_CSVS_T46 = [
    "th18-games.csv", "th20-games.csv", "th31-games.csv", "th32-b-games.csv",
    "th33-games.csv", "th34-games.csv", "th35-b-games.csv", "th36-b-games.csv",
    "th37-b-games.csv", "th38-b-games.csv", "th39-b-games.csv", "th40-b-games.csv",
    "th41-b-games.csv", "th42-b-games.csv", "th43-b-games.csv", "th44-b-games.csv",
    "th45-b-games.csv",
]
PRIOR_A_CSVS_T47 = PRIOR_A_CSVS_T46 + ["th46-a-games.csv"]
PRIOR_B_CSVS_T47 = PRIOR_B_CSVS_T46 + ["th46-b-games.csv"]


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

        self.legal_mask = np.zeros((self.NI, self.A), dtype=bool)
        for i in range(self.NI):
            for a in self.legal[i]:
                self.legal_mask[i, int(a)] = True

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


def verdict_of(ci: dict, helps: str, hurts: str) -> str:
    if ci["ci_hi"] < 0.85:
        return helps
    if ci["ci_lo"] > 1.15:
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
# Recount a single topic (T46 or T47)
# ---------------------------------------------------------------------------

def recount_topic(topic: str, arms: list[str], base_arm: str, tight_arm: str, loose_arm: str,
                  native_arm: str, seed_lo: int, seed_hi: int,
                  prior_a_csvs: list[str], prior_b_csvs: list[str],
                  expected_prior: int, summary_name: str,
                  verdict_labels: dict, prefix: str,
                  check_spread_corr: bool = False) -> dict:
    tdir = SCRATCH / topic.lower() / "main"
    ref_summary = json.loads((RESULTS_DIR / summary_name).read_text(encoding="utf-8"))

    dedup_a = check_dedup_domain(topic, "a", tdir / "main_a_manifest.json", prior_a_csvs, seed_lo, seed_hi, expected_prior)
    dedup_b = check_dedup_domain(topic, "b", tdir / "main_b_manifest.json", prior_b_csvs, seed_lo, seed_hi, expected_prior)

    sys.path.insert(0, str(SCRIPT_DIR))
    import th_games as G
    import th22_games as G22

    pg_a_ref = pd.read_csv(RESULTS_DIR / f"{prefix}-a-per-game.csv")
    ct_a_ref = pd.read_csv(RESULTS_DIR / f"{prefix}-a-contrasts.csv")
    games_a_ref = pd.read_csv(RESULTS_DIR / f"{prefix}-a-games.csv")
    order_a = games_a_ref["game"].tolist()

    max_nc_err_a = 0.0
    max_ema_nc_err_a = 0.0
    max_mix_err_a = 0.0
    max_ema_mix_err_a = 0.0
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

            log_t600s, log_t1200s, log_et1200s = [], [], []
            log_mixs, log_emixs = [], []
            d1e3s, ed1e3s, md1e3s = [], [], []

            for s in seeds:
                sobj = aobj["seeds"][s]
                for ck in ("600", "900", "1000", "1100", "1200"):
                    pol = np.asarray(sobj["ckpts"][ck], dtype=np.float64)
                    epol = np.asarray(sobj["ema_ckpts"][ck], dtype=np.float64)
                    nc = sf.nash_conv(pol)
                    enc = sf.nash_conv(epol)
                    max_nc_err_a = max(max_nc_err_a, abs(nc - float(sobj["t29_ckpt_nc"][ck])))
                    max_ema_nc_err_a = max(max_ema_nc_err_a, abs(enc - float(sobj["t29_ema_ckpt_nc"][ck])))
                    if ck == "600":
                        log_t600s.append(math.log(max(nc, FLOOR)))
                    if ck == "1200":
                        log_t1200s.append(math.log(max(nc, FLOOR)))
                        log_et1200s.append(math.log(max(enc, FLOOR)))
                        d1e3s.append(G22.dropped_metrics(g_th, sol, G22.map_t29_to_th_sigma(g_th, pol))["dropped_1e3"])
                        ed1e3s.append(G22.dropped_metrics(g_th, sol, G22.map_t29_to_th_sigma(g_th, epol))["dropped_1e3"])

                mpol = sf.avg_pol_by_reach([np.asarray(sobj["ckpts"][c], dtype=np.float64) for c in mix_ckpts], mix_w)
                empol = sf.avg_pol_by_reach([np.asarray(sobj["ema_ckpts"][c], dtype=np.float64) for c in mix_ckpts], mix_w)
                mnc = sf.nash_conv(mpol)
                emnc = sf.nash_conv(empol)
                max_mix_err_a = max(max_mix_err_a, abs(mnc - float(sobj["t29_mix_nc"])))
                max_ema_mix_err_a = max(max_ema_mix_err_a, abs(emnc - float(sobj["t29_ema_mix_nc"])))
                log_mixs.append(math.log(max(mnc, FLOOR)))
                log_emixs.append(math.log(max(emnc, FLOOR)))
                md1e3s.append(G22.dropped_metrics(g_th, sol, G22.map_t29_to_th_sigma(g_th, mpol))["dropped_1e3"])

            sub_r = raw_df[raw_df["arm"] == arm]
            w600 = float(sub_r[sub_r["t"].isin(W600_CKPTS)].groupby("train_seed")["level"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean())
            ew600 = float(sub_r[sub_r["t"].isin(W600_CKPTS)].groupby("train_seed")["ema_num"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean())
            w1200 = float(sub_r[sub_r["t"].isin(W1200_CKPTS)].groupby("train_seed")["level"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean())
            ew1200 = float(sub_r[sub_r["t"].isin(W1200_CKPTS)].groupby("train_seed")["ema_num"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean())

            rec = dict(
                game=gname, arm=arm,
                log_w600=w600, log_ema_w600=ew600,
                log_w1200=w1200, log_ema_w1200=ew1200,
                log_t600=float(np.mean(log_t600s)),
                log_t1200=float(np.mean(log_t1200s)),
                log_ema_t1200=float(np.mean(log_et1200s)),
                log_mix=float(np.mean(log_mixs)),
                log_ema_mix=float(np.mean(log_emixs)),
                dropped_1e3_t1200=float(np.mean(d1e3s)),
                dropped_1e3_ema_t1200=float(np.mean(ed1e3s)),
                dropped_1e3_mix=float(np.mean(md1e3s)),
            )
            rows_a.append(rec)

            ref_r = pg_a_ref[(pg_a_ref["game"] == gname) & (pg_a_ref["arm"] == arm)].iloc[0]
            for col in ("log_w600", "log_ema_w600", "log_w1200", "log_ema_w1200",
                        "log_t600", "log_t1200", "log_ema_t1200", "log_mix", "log_ema_mix"):
                max_pg_err_a = max(max_pg_err_a, abs(rec[col] - float(ref_r[col])))
            for col in ("dropped_1e3_t1200", "dropped_1e3_ema_t1200", "dropped_1e3_mix"):
                max_d1e3_err_a = max(max_d1e3_err_a, abs(rec[col] - float(ref_r[col])))

    df_a = pd.DataFrame(rows_a)
    piv_a = {m: df_a.pivot(index="game", columns="arm", values=m).loc[order_a]
             for m in ("log_w600", "log_ema_w600", "log_w1200", "log_ema_w1200",
                       "log_t600", "log_t1200", "log_ema_t1200", "log_mix", "log_ema_mix")}

    # Domain B
    pg_b_ref = pd.read_csv(RESULTS_DIR / f"{prefix}-b-per-game.csv")
    ct_b_ref = pd.read_csv(RESULTS_DIR / f"{prefix}-b-contrasts.csv")
    games_b_ref = pd.read_csv(RESULTS_DIR / f"{prefix}-b-games.csv")
    order_b = games_b_ref["game"].tolist()

    max_nc_err_b = 0.0
    max_ema_nc_err_b = 0.0
    max_pg_err_b = 0.0
    max_ce_err_b = 0.0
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

            lt300, let300, lt600, let600 = [], [], [], []
            lce300, lece300, lce600, lece600 = [], [], [], []
            lc01_300, lec01_300, lc01_600, lec01_600 = [], [], [], []

            for s in seeds:
                sobj = aobj["seeds"][s]
                for ck in ("300", "600"):
                    pol = np.asarray(sobj["ckpts"][ck], dtype=np.float64)
                    epol = np.asarray(sobj["ema_ckpts"][ck], dtype=np.float64)
                    nc = sf.nash_conv(pol)
                    enc = sf.nash_conv(epol)
                    max_nc_err_b = max(max_nc_err_b, abs(nc - float(sobj["t29_ckpt_nc"][ck])))
                    max_ema_nc_err_b = max(max_ema_nc_err_b, abs(enc - float(sobj["t29_ema_ckpt_nc"][ck])))
                    ce = sf.cond_expl_by_type(pol)
                    ece = sf.cond_expl_by_type(epol)
                    c01 = (P_TYPE_B[0] * ce[0] + P_TYPE_B[1] * ce[1]) / (P_TYPE_B[0] + P_TYPE_B[1])
                    ec01 = (P_TYPE_B[0] * ece[0] + P_TYPE_B[1] * ece[1]) / (P_TYPE_B[0] + P_TYPE_B[1])
                    if ck == "300":
                        lt300.append(math.log(max(nc, FLOOR)))
                        let300.append(math.log(max(enc, FLOOR)))
                        lce300.append(math.log(max(ce[3], FLOOR)))
                        lece300.append(math.log(max(ece[3], FLOOR)))
                        lc01_300.append(math.log(max(c01, FLOOR)))
                        lec01_300.append(math.log(max(ec01, FLOOR)))
                    else:
                        lt600.append(math.log(max(nc, FLOOR)))
                        let600.append(math.log(max(enc, FLOOR)))
                        lce600.append(math.log(max(ce[3], FLOOR)))
                        lece600.append(math.log(max(ece[3], FLOOR)))
                        lc01_600.append(math.log(max(c01, FLOOR)))
                        lec01_600.append(math.log(max(ec01, FLOOR)))

            sub_r = raw_df[raw_df["arm"] == arm]
            w300 = float(sub_r[sub_r["t"].isin(W300_CKPTS)].groupby("train_seed")["level"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean())
            ew300 = float(sub_r[sub_r["t"].isin(W300_CKPTS)].groupby("train_seed")["ema_num"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean())
            w600 = float(sub_r[sub_r["t"].isin(W600_CKPTS)].groupby("train_seed")["level"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean())
            ew600 = float(sub_r[sub_r["t"].isin(W600_CKPTS)].groupby("train_seed")["ema_num"].apply(lambda x: np.log(np.maximum(x.astype(float), FLOOR)).mean()).mean())

            sp_early = float(sub_r[sub_r["t"] <= 100]["spread"].astype(float).mean()) if "spread" in sub_r.columns else float("nan")
            sp_mid = float(sub_r[(sub_r["t"] > 200) & (sub_r["t"] <= 400)]["spread"].astype(float).mean()) if "spread" in sub_r.columns else float("nan")
            sp_late = float(sub_r[sub_r["t"] > 480]["spread"].astype(float).mean()) if "spread" in sub_r.columns else float("nan")
            sp_mean = float(sub_r["spread"].astype(float).mean()) if "spread" in sub_r.columns else float("nan")
            sp_min = float(sub_r["spread"].astype(float).min()) if "spread" in sub_r.columns else float("nan")

            rec = dict(
                game=gname, arm=arm,
                log_w300=w300, log_ema_w300=ew300,
                log_w600=w600, log_ema_w600=ew600,
                log_t300=float(np.mean(lt300)), log_ema_t300=float(np.mean(let300)),
                log_t600=float(np.mean(lt600)), log_ema_t600=float(np.mean(let600)),
                log_ce_t3_t300=float(np.mean(lce300)), log_ece_t3_t300=float(np.mean(lece300)),
                log_ce_t3_t600=float(np.mean(lce600)), log_ece_t3_t600=float(np.mean(lece600)),
                log_common01_t300=float(np.mean(lc01_300)), log_ecommon01_t300=float(np.mean(lec01_300)),
                log_common01_t600=float(np.mean(lc01_600)), log_ecommon01_t600=float(np.mean(lec01_600)),
                spread_early=sp_early, spread_mid=sp_mid, spread_late=sp_late,
                spread_mean=sp_mean, spread_min=sp_min,
            )
            rows_b.append(rec)

            ref_r = pg_b_ref[(pg_b_ref["game"] == gname) & (pg_b_ref["arm"] == arm)].iloc[0]
            for col in ("log_w300", "log_ema_w300", "log_w600", "log_ema_w600",
                        "log_t300", "log_ema_t300", "log_t600", "log_ema_t600"):
                max_pg_err_b = max(max_pg_err_b, abs(rec[col] - float(ref_r[col])))
            for col in ("log_ce_t3_t300", "log_ece_t3_t300", "log_ce_t3_t600", "log_ece_t3_t600",
                        "log_common01_t300", "log_ecommon01_t300", "log_common01_t600", "log_ecommon01_t600"):
                max_ce_err_b = max(max_ce_err_b, abs(rec[col] - float(ref_r[col])))

    df_b = pd.DataFrame(rows_b)
    piv_b = {m: df_b.pivot(index="game", columns="arm", values=m).loc[order_b]
             for m in ("log_w300", "log_ema_w300", "log_w600", "log_ema_w600",
                       "log_t300", "log_ema_t300", "log_t600", "log_ema_t600",
                       "log_ce_t3_t300", "log_ece_t3_t300", "log_ce_t3_t600", "log_ece_t3_t600",
                       "log_common01_t300", "log_ecommon01_t300", "log_common01_t600", "log_ecommon01_t600",
                       "spread_early", "spread_mid", "spread_late", "spread_mean", "spread_min")}

    # Primary & raw contrasts
    h1_key, h2_key, h3_key, h4_key = verdict_labels["keys"]
    c_prim = {
        h1_key: paired_log_ratio_ci(piv_a["log_ema_w1200"][tight_arm].values, piv_a["log_ema_w1200"][base_arm].values),
        h2_key: paired_log_ratio_ci(piv_b["log_ema_w600"][tight_arm].values, piv_b["log_ema_w600"][base_arm].values),
        h3_key: paired_log_ratio_ci(piv_a["log_ema_w1200"][loose_arm].values, piv_a["log_ema_w1200"][base_arm].values),
        h4_key: paired_log_ratio_ci(piv_b["log_ema_w600"][loose_arm].values, piv_b["log_ema_w600"][base_arm].values),
    }
    c_raw = {
        h1_key: paired_log_ratio_ci(piv_a["log_w1200"][tight_arm].values, piv_a["log_w1200"][base_arm].values),
        h2_key: paired_log_ratio_ci(piv_b["log_w600"][tight_arm].values, piv_b["log_w600"][base_arm].values),
        h3_key: paired_log_ratio_ci(piv_a["log_w1200"][loose_arm].values, piv_a["log_w1200"][base_arm].values),
        h4_key: paired_log_ratio_ci(piv_b["log_w600"][loose_arm].values, piv_b["log_w600"][base_arm].values),
    }

    verdicts = {
        h1_key: verdict_of(c_prim[h1_key], *verdict_labels["h1"]),
        h2_key: verdict_of(c_prim[h2_key], *verdict_labels["h2"]),
        h3_key: verdict_of(c_prim[h3_key], *verdict_labels["h3"]),
        h4_key: verdict_of(c_prim[h4_key], *verdict_labels["h4"]),
    }
    s_t = pair_state(verdicts[h1_key], verdicts[h2_key], *verdict_labels["h1"], *verdict_labels["h2"])
    s_l = pair_state(verdicts[h3_key], verdicts[h4_key], *verdict_labels["h3"], *verdict_labels["h4"])
    outcome_row = combined_row(s_t, s_l)

    raw_verdicts = {
        h1_key: verdict_of(c_raw[h1_key], *verdict_labels["h1"]),
        h2_key: verdict_of(c_raw[h2_key], *verdict_labels["h2"]),
        h3_key: verdict_of(c_raw[h3_key], *verdict_labels["h3"]),
        h4_key: verdict_of(c_raw[h4_key], *verdict_labels["h4"]),
    }
    rs_t = pair_state(raw_verdicts[h1_key], raw_verdicts[h2_key], *verdict_labels["h1"], *verdict_labels["h2"])
    rs_l = pair_state(raw_verdicts[h3_key], raw_verdicts[h4_key], *verdict_labels["h3"], *verdict_labels["h4"])
    raw_outcome_row = combined_row(rs_t, rs_l)

    max_ct_err = 0.0
    for k, df_ref, col_prefix in [
        (h1_key, ct_a_ref, f"{h1_key}_"),
        (h3_key, ct_a_ref, f"{h3_key}_"),
        (h2_key, ct_b_ref, f"{h2_key}_"),
        (h4_key, ct_b_ref, f"{h4_key}_"),
    ]:
        row_ref = df_ref[df_ref["key"].str.startswith(col_prefix)].iloc[0]
        for fld in ("ratio", "ci_lo", "ci_hi", "t_stat", "p_two_sided", "log_mean", "log_sd", "log_se"):
            max_ct_err = max(max_ct_err, abs(c_prim[k][fld] - float(row_ref[fld])))
        assert c_prim[k]["wins"] == int(row_ref["wins"])

    sec = {
        f"A_{base_arm}_over_{native_arm}_ema_w1200": paired_log_ratio_ci(piv_a["log_ema_w1200"][base_arm].values, piv_a["log_ema_w1200"][native_arm].values),
        f"A_{loose_arm}_over_{tight_arm}_ema_w1200": paired_log_ratio_ci(piv_a["log_ema_w1200"][loose_arm].values, piv_a["log_ema_w1200"][tight_arm].values),
        f"A_{base_arm}_over_{native_arm}_w1200": paired_log_ratio_ci(piv_a["log_w1200"][base_arm].values, piv_a["log_w1200"][native_arm].values),
        f"B_{base_arm}_over_{native_arm}_ema_w600": paired_log_ratio_ci(piv_b["log_ema_w600"][base_arm].values, piv_b["log_ema_w600"][native_arm].values),
        f"B_{loose_arm}_over_{tight_arm}_ema_w600": paired_log_ratio_ci(piv_b["log_ema_w600"][loose_arm].values, piv_b["log_ema_w600"][tight_arm].values),
        f"B_{base_arm}_over_{native_arm}_w600": paired_log_ratio_ci(piv_b["log_w600"][base_arm].values, piv_b["log_w600"][native_arm].values),
        f"B_{tight_arm}_over_{base_arm}_ce_t3_t600": paired_log_ratio_ci(piv_b["log_ce_t3_t600"][tight_arm].values, piv_b["log_ce_t3_t600"][base_arm].values),
        f"B_{tight_arm}_over_{base_arm}_ece_t3_t600": paired_log_ratio_ci(piv_b["log_ece_t3_t600"][tight_arm].values, piv_b["log_ece_t3_t600"][base_arm].values),
        f"B_{loose_arm}_over_{base_arm}_ce_t3_t600": paired_log_ratio_ci(piv_b["log_ce_t3_t600"][loose_arm].values, piv_b["log_ce_t3_t600"][base_arm].values),
        f"B_{loose_arm}_over_{base_arm}_ece_t3_t600": paired_log_ratio_ci(piv_b["log_ece_t3_t600"][loose_arm].values, piv_b["log_ece_t3_t600"][base_arm].values),
        f"B_{tight_arm}_over_{base_arm}_common01_t600": paired_log_ratio_ci(piv_b["log_common01_t600"][tight_arm].values, piv_b["log_common01_t600"][base_arm].values),
        f"B_{tight_arm}_over_{base_arm}_ecommon01_t600": paired_log_ratio_ci(piv_b["log_ecommon01_t600"][tight_arm].values, piv_b["log_ecommon01_t600"][base_arm].values),
        f"B_{loose_arm}_over_{base_arm}_common01_t600": paired_log_ratio_ci(piv_b["log_common01_t600"][loose_arm].values, piv_b["log_common01_t600"][base_arm].values),
        f"B_{loose_arm}_over_{base_arm}_ecommon01_t600": paired_log_ratio_ci(piv_b["log_ecommon01_t600"][loose_arm].values, piv_b["log_ecommon01_t600"][base_arm].values),
    }
    ema_over_raw_a = {a: paired_log_ratio_ci(piv_a["log_ema_w1200"][a].values, piv_a["log_w1200"][a].values) for a in arms}
    ema_over_raw_b = {a: paired_log_ratio_ci(piv_b["log_ema_w600"][a].values, piv_b["log_w600"][a].values) for a in arms}

    diag_a = {}
    for a in arms:
        sa = df_a[df_a["arm"] == a]
        diag_a[a] = dict(
            d1e3_t1200=float(sa["dropped_1e3_t1200"].mean()),
            d1e3_ema_t1200=float(sa["dropped_1e3_ema_t1200"].mean()),
            d1e3_mix=float(sa["dropped_1e3_mix"].mean()),
        )

    spread_corrs = {}
    max_corr_err = 0.0
    if check_spread_corr:
        ref_corrs = ref_summary["domain_b"]["spread_correlations"]
        x_mean = piv_b["spread_mean"][base_arm].values
        x_late = piv_b["spread_late"][base_arm].values
        x_early = piv_b["spread_early"][base_arm].values
        y_t_ema = (piv_b["log_ema_w600"][tight_arm] - piv_b["log_ema_w600"][base_arm]).values
        y_l_ema = (piv_b["log_ema_w600"][loose_arm] - piv_b["log_ema_w600"][base_arm]).values
        y_t_raw = (piv_b["log_w600"][tight_arm] - piv_b["log_w600"][base_arm]).values
        y_l_raw = (piv_b["log_w600"][loose_arm] - piv_b["log_w600"][base_arm]).values

        pairs = [
            ("pt10_mean_spread_vs_log_fn35_pt10_ema", x_mean, y_t_ema),
            ("pt10_mean_spread_vs_log_fn50_pt10_ema", x_mean, y_l_ema),
            ("pt10_late_spread_vs_log_fn35_pt10_ema", x_late, y_t_ema),
            ("pt10_late_spread_vs_log_fn50_pt10_ema", x_late, y_l_ema),
            ("pt10_early_spread_vs_log_fn35_pt10_ema", x_early, y_t_ema),
            ("pt10_early_spread_vs_log_fn50_pt10_ema", x_early, y_l_ema),
            ("pt10_mean_spread_vs_log_fn35_pt10_raw", x_mean, y_t_raw),
            ("pt10_mean_spread_vs_log_fn50_pt10_raw", x_mean, y_l_raw),
        ]
        for key, xv, yv in pairs:
            pr = stats.pearsonr(xv, yv)
            sr = stats.spearmanr(xv, yv)
            rec_c = dict(
                n=int(len(xv)),
                pearson_r=float(pr.statistic),
                pearson_p=float(pr.pvalue),
                spearman_rho=float(sr.statistic),
                spearman_p=float(sr.pvalue),
            )
            spread_corrs[key] = rec_c
            if key in ref_corrs:
                for fld in ("pearson_r", "pearson_p", "spearman_rho", "spearman_p"):
                    max_corr_err = max(max_corr_err, abs(rec_c[fld] - float(ref_corrs[key][fld])))

    assert verdicts == ref_summary["verdicts"], f"{topic} verdict mismatch: {verdicts} vs {ref_summary['verdicts']}"
    assert outcome_row == ref_summary["outcome"]["row"], f"{topic} outcome mismatch"
    assert raw_verdicts == ref_summary["raw_secondary_verdicts"], f"{topic} raw verdict mismatch"
    assert raw_outcome_row == ref_summary["raw_secondary_outcome"]["row"], f"{topic} raw outcome mismatch"

    return dict(
        topic=topic,
        dedup_a=dedup_a,
        dedup_b=dedup_b,
        max_nc_err_a=max_nc_err_a,
        max_ema_nc_err_a=max_ema_nc_err_a,
        max_mix_err_a=max_mix_err_a,
        max_ema_mix_err_a=max_ema_mix_err_a,
        max_d1e3_err_a=max_d1e3_err_a,
        max_pg_err_a=max_pg_err_a,
        max_nc_err_b=max_nc_err_b,
        max_ema_nc_err_b=max_ema_nc_err_b,
        max_pg_err_b=max_pg_err_b,
        max_ce_err_b=max_ce_err_b,
        max_ct_err=max_ct_err,
        primary=c_prim,
        raw_secondary=c_raw,
        verdicts=verdicts,
        outcome_row=outcome_row,
        raw_verdicts=raw_verdicts,
        raw_outcome_row=raw_outcome_row,
        secondaries=sec,
        ema_over_raw_a=ema_over_raw_a,
        ema_over_raw_b=ema_over_raw_b,
        diag_a=diag_a,
        spread_corrs=spread_corrs,
        max_corr_err=max_corr_err,
        spread_min_b=float(piv_b["spread_min"].to_numpy().min()) if check_spread_corr else float("nan"),
    )


def check_git_clean_trainers() -> dict:
    r1 = subprocess.run(
        ["git", "-C", str(LAB_DIR), "diff", "a70e3e1..HEAD", "--", "experiments/t29_learn.py", "experiments/t94_trainer.py"],
        capture_output=True, text=True, check=True,
    )
    return dict(head_range_empty=(r1.stdout == ""))


def check_lean_static() -> dict:
    r = subprocess.run(["git", "-C", str(LEAN_DIR), "diff", "2eff428..f9b7ab3", "--stat"], capture_output=True, text=True, check=True)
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
    thm_t19 = sum(
        1 for ln in (LEAN_DIR / "SrLean" / "InexactAnchor.lean").read_text(encoding="utf-8").splitlines()
        if re.match(r"^theorem ", ln)
    )
    return dict(
        files_changed=files_changed,
        tiers_1_to_18_untouched=(set(files_changed) == {"SrLean.lean", "SrLean/InexactAnchor.lean", "verify_axioms.lean"}),
        sorry_hits=sorry_hits,
        axiom_code_hits=axiom_code_hits,
        set_option_hits=opt_hits,
        strict_theorem_all=thm_all,
        strict_theorem_t19=thm_t19,
    )


def compute_accounting() -> dict:
    caps = {"T46": 0.60, "T47": 0.60, "L19": 0.15, "RT21": 0.05}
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
    out["TOTAL"] = dict(core_s=grand_s, core_hr=grand_s / 3600.0, cap_hr=1.40, within_cap=(grand_s / 3600.0 <= 1.40))
    return out


def fmt_ci(c: dict) -> str:
    return f"{c['ratio']:.4f} [{c['ci_lo']:.4f}, {c['ci_hi']:.4f}] w={c['wins']}/8 p={c['p_two_sided']:.4g}"


def main():
    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    log("=== THEORY BATCH 21 INDEPENDENT RECOUNT (RT21) ===")
    git_check = check_git_clean_trainers()
    log(f"Shared trainers untouched (t29_learn.py, t94_trainer.py): a70e3e1..HEAD={git_check['head_range_empty']}")

    t46 = recount_topic(
        topic="T46",
        arms=["every100_kl", "ema99_kl", "ema99_rnad_split", "ema99_rnad_pure"],
        base_arm="ema99_kl", tight_arm="ema99_rnad_pure", loose_arm="ema99_rnad_split", native_arm="every100_kl",
        seed_lo=1230000, seed_hi=1230999,
        prior_a_csvs=PRIOR_A_CSVS_T46, prior_b_csvs=PRIOR_B_CSVS_T46, expected_prior=136,
        summary_name="th46-summary.json", prefix="th46",
        verdict_labels=dict(
            keys=("RR1", "RR2", "RR3", "RR4"),
            h1=("PURE RNAD HELPS A5", "PURE RNAD HURTS A5"),
            h2=("PURE RNAD HELPS S8", "PURE RNAD HURTS S8"),
            h3=("SPLIT RNAD HELPS A5", "SPLIT RNAD HURTS A5"),
            h4=("SPLIT RNAD HELPS S8", "SPLIT RNAD HURTS S8"),
        ),
        check_spread_corr=False,
    )

    t47 = recount_topic(
        topic="T47",
        arms=["every100_pt10", "ema99_pt10", "ema99_fn35", "ema99_fn50"],
        base_arm="ema99_pt10", tight_arm="ema99_fn35", loose_arm="ema99_fn50", native_arm="every100_pt10",
        seed_lo=1231000, seed_hi=1231999,
        prior_a_csvs=PRIOR_A_CSVS_T47, prior_b_csvs=PRIOR_B_CSVS_T47, expected_prior=144,
        summary_name="th47-summary.json", prefix="th47",
        verdict_labels=dict(
            keys=("SS1", "SS2", "SS3", "SS4"),
            h1=("FIXED NORM 0.35 HELPS A5", "FIXED NORM 0.35 HURTS A5"),
            h2=("FIXED NORM 0.35 HELPS S8", "FIXED NORM 0.35 HURTS S8"),
            h3=("FIXED NORM 0.50 HELPS A5", "FIXED NORM 0.50 HURTS A5"),
            h4=("FIXED NORM 0.50 HELPS S8", "FIXED NORM 0.50 HURTS S8"),
        ),
        check_spread_corr=True,
    )

    for res in (t46, t47):
        log(f"\n--- {res['topic']} ---")
        log(f"Dedup A: {res['dedup_a']}")
        log(f"Dedup B: {res['dedup_b']}")
        log(
            f"Max errors A: nc={res['max_nc_err_a']:.2e} ema_nc={res['max_ema_nc_err_a']:.2e} "
            f"mix={res['max_mix_err_a']:.2e} ema_mix={res['max_ema_mix_err_a']:.2e} "
            f"d1e3={res['max_d1e3_err_a']:.2e} pg={res['max_pg_err_a']:.2e}"
        )
        log(
            f"Max errors B: nc={res['max_nc_err_b']:.2e} ema_nc={res['max_ema_nc_err_b']:.2e} "
            f"pg={res['max_pg_err_b']:.2e} ce/c01={res['max_ce_err_b']:.2e} | contrasts={res['max_ct_err']:.2e}"
        )
        log(f"Primary EMA outcome: {res['outcome_row']} | {res['verdicts']}")
        for k, v in res["primary"].items():
            log(f"  {k} (EMA): {fmt_ci(v)}")
        log(f"Secondary raw outcome: {res['raw_outcome_row']} | {res['raw_verdicts']}")
        for k, v in res["raw_secondary"].items():
            log(f"  {k} (raw): {fmt_ci(v)}")
        log("Key secondaries:")
        for k, v in res["secondaries"].items():
            log(f"  {k}: {fmt_ci(v)}")
        log("Per-arm EMA/raw A (w1200):")
        for a, v in res["ema_over_raw_a"].items():
            log(f"  {a}: {fmt_ci(v)}")
        log("Per-arm EMA/raw B (w600):")
        for a, v in res["ema_over_raw_b"].items():
            log(f"  {a}: {fmt_ci(v)}")
        log(f"Diagnostics A: {res['diag_a']}")
        if res["spread_corrs"]:
            log(f"Domain B spread min={res['spread_min_b']:.6f} | max corr err vs summary={res['max_corr_err']:.2e}")
            for ck, cv in res["spread_corrs"].items():
                log(
                    f"  {ck}: r={cv['pearson_r']:.4f} (p={cv['pearson_p']:.4g}) | "
                    f"rho={cv['spearman_rho']:.4f} (p={cv['spearman_p']:.4g})"
                )

    lean = check_lean_static()
    log("\n--- L19 Static Audit ---")
    log(f"Files changed (2eff428..f9b7ab3): {lean['files_changed']} | Tiers 1-18 untouched={lean['tiers_1_to_18_untouched']}")
    log(f"sorry={lean['sorry_hits']} axiom_code={lean['axiom_code_hits']} set_option={lean['set_option_hits']} strict_theorem_all={lean['strict_theorem_all']} strict_theorem_t19={lean['strict_theorem_t19']}")

    acct = compute_accounting()
    log("\n--- Compute Accounting (runs.csv) ---")
    for k, v in acct.items():
        if k == "TOTAL":
            log(f"  TOTAL: {v['core_s']:.1f} core_s ({v['core_hr']:.4f} / {v['cap_hr']:.2f} core_hr) within_cap={v['within_cap']}")
        else:
            log(f"  {k}: {v['runs']} runs, {v['core_s']:.1f} core_s ({v['core_hr']:.4f} / {v['cap_hr']:.2f} core_hr) within_cap={v['within_cap']}")

    out_txt = RESULTS_DIR / "recount-tb21.txt"
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"\nSaved report to {out_txt}")


if __name__ == "__main__":
    main()
