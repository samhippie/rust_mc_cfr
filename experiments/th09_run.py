"""Theory Batch 2 T9: Complete, resumable Phase B runner.

NEVER run Phase B on test seeds (944,000-945,899) until Phase A gate is approved!
All heavy runs execute through th_slot.py (1 physical core, idle priority, CUDA_VISIBLE_DEVICES=-1).

Usage:
    python code/rust_mc_cfr-lab/experiments/th09_run.py --phase all|exact|uc|sample [--dry-run]
"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import th09_games as T9

EXACT_EXE = "F:/claude-hdd-scratch/theory/T09/th09_exact.exe"
SAMPLE_EXE = "F:/claude-hdd-scratch/theory/T09/th09_sample.exe"
LAB_EXE = "F:/claude-hdd-scratch/theory/bin/lab-edf5768.exe"
DATA_DIR = "F:/claude-hdd-scratch/theory/T09/phase_b"
TREE_DIR = f"{DATA_DIR}/trees"


def load_done(path):
    done = {}
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                done[rec["key"]] = rec
    return done


def append_rec(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def run_cmd(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"Failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[:400]}")
    return r.stdout


def build_exact_jobs():
    jobs = []
    # Family 1: one_stage (exact CFR+ and PDCFR+)
    for kind in T9.ONE_STAGE_SUBFAMILIES:
        eps_list = T9.EPS_EXACT_FINE if kind in ("split", "both") else T9.EPS_EXACT
        for d, seed in enumerate(T9.ONE_STAGE_SEEDS[kind]):
            for eps in eps_list:
                for rule in ("cfr+", "pdcfr+"):
                    if kind in ("split", "both"):
                        hor = 10_000
                    else:
                        hor = min(500_000, int(max(30_000, 40.0 / (eps * eps))))
                    jobs.append(("one_stage", kind, d, seed, eps, rule, hor))

    # Family 2: two_stage (12 paired draws x 6 unique subfamilies; NN === D_coupled_s2 deduplicated)
    # Tightened grid per pre-run amendment: eps in {0.1, 0.0316, 0.01}
    # Note: CFR+ only needs E3 avg wait to delta=0.01 (O(1/eps)), NOT 1.5M last-iterate horizon!
    for kind in T9.TWO_STAGE_UNIQUE:
        for d, seed in enumerate(T9.TWO_STAGE_SEEDS):
            for eps in T9.EPS_TWO_STAGE:
                for rule in ("cfr+", "pdcfr+"):
                    if kind in ("EN", "NE"):
                        hor = int(max(15_000, min(120_000, 1200.0 / eps)))
                    elif rule == "cfr+":
                        hor = int(max(20_000, min(120_000, 1500.0 / eps)))
                    else:  # pdcfr+ on LN, NL, D_event_only_s2, D_coupled_s2 (=== NN)
                        hor = int(max(40_000, min(1_500_000, 150.0 / (eps * eps))))
                    jobs.append(("two_stage", kind, d, seed, eps, rule, hor))

    # Family 3: control_tiny_price (6 draws, PDCFR+ pass-by-pass burst scaling)
    for d, seed in enumerate(T9.TINY_PRICE_SEEDS):
        for eps in (0.1, 0.03162277660168379, 0.01):
            hor = int(max(40_000, min(500_000, 1500.0 / eps)))
            jobs.append(("tiny_price", "tiny_price", d, seed, eps, "pdcfr+", hor))
    return jobs


def build_uc_jobs():
    jobs = []
    # E1: UC on split and both, eps in {1e-1..1e-4}, BOTH /fitmin:1e-9 and /fitmin:1e-13
    for kind in ("split", "both"):
        for d, seed in enumerate(T9.ONE_STAGE_SEEDS[kind]):
            for eps in (1e-1, 10.0 ** -1.5, 1e-2, 10.0 ** -2.5, 1e-3, 1e-4):
                for flabel, frule in (("fitmin_1e-9", T9.UC_DEFAULT), ("fitmin_1e-13", T9.UC_FITMIN13)):
                    jobs.append(("one_stage", kind, d, seed, eps, flabel, frule, 1000))
    # E3: UC on EN, NE, LN, NL, D_coupled_s2 (=== NN), eps in {0.1, 0.0316, 0.01}
    # Uses default /fitmin:1e-9 (note E1 checks /fitmin:1e-13 separately on split/both)
    for kind in ("EN", "NE", "LN", "NL", "D_coupled_s2"):
        for d, seed in enumerate(T9.TWO_STAGE_SEEDS):
            for eps in T9.EPS_TWO_STAGE:
                hor = int(max(5_000, min(15_000, 150.0 / eps))) if kind in ("EN", "NE") else int(max(10_000, min(40_000, 400.0 / eps)))
                jobs.append(("two_stage", kind, d, seed, eps, "fitmin_1e-9", T9.UC_DEFAULT, hor))
    return jobs


def build_sample_jobs(runs=10):
    jobs = []
    modes = ("cfr_es", "cfr_esb", "dcfr_esb", "plus_es", "cfr_os")
    for mode in modes:
        for kind in T9.ONE_STAGE_SUBFAMILIES:
            eps_list = T9.EPS_SAMPLE_FAST if kind in ("split", "both") else T9.EPS_SAMPLE
            for d, seed in enumerate(T9.ONE_STAGE_SEEDS[kind]):
                for eps in eps_list:
                    # Sized for primary delta = 0.15 (with generous margin; ~0.14 core-hr total)
                    if kind in ("split", "both"):
                        bud_trav = int(max(3000, round(300.0 / eps)))
                    elif mode in ("cfr_esb", "dcfr_esb"):
                        bud_trav = int(max(3000, round(8.0 / (eps * eps))))
                    elif mode == "cfr_os":
                        bud_trav = int(max(5000, round(40.0 / (eps * eps))))
                    elif mode == "plus_es":
                        bud_trav = int(max(4000, round(25.0 / (eps * eps))))
                    else:  # cfr_es
                        bud_trav = int(max(3000, round(15.0 / (eps * eps))))
                    bud_trav = min(bud_trav, 6_000_000)
                    jobs.append((mode, kind, d, seed, eps, "traversals", bud_trav, runs))

    # S3 deciding clock: equal-nodes on 'neither' for cfr_es vs cfr_os (sized for delta=0.15)
    for mode in ("cfr_es", "cfr_os"):
        for d, seed in enumerate(T9.ONE_STAGE_SEEDS["neither"]):
            for eps in T9.EPS_SAMPLE:
                bud_nodes = int(max(40_000, round(300.0 / (eps * eps))))
                bud_nodes = min(bud_nodes, 40_000_000)
                jobs.append((mode, "neither", d, seed, eps, "nodes", bud_nodes, runs))
    return jobs


def run_exact(dry_run=False):
    out_path = f"{DATA_DIR}/exact.jsonl"
    done = load_done(out_path)
    jobs = build_exact_jobs()
    todo = [j for j in jobs if f"{j[0]}|{j[1]}|{j[2]}|{j[4]:.6e}|{j[5]}" not in done]
    print(f"exact: {len(jobs)} total, {len(done)} done, {len(todo)} todo")
    if dry_run:
        return
    os.makedirs(TREE_DIR, exist_ok=True)
    for fam, kind, d, seed, eps, rule, hor in todo:
        key = f"{fam}|{kind}|{d}|{eps:.6e}|{rule}"
        if fam == "one_stage":
            game, _, _ = T9.build_one_stage(kind, eps, T9.draw_one_stage(seed))
            meta = {}
        elif fam == "two_stage":
            game, _, _ = T9.build_two_stage(kind, eps, T9.draw_two_stage(seed))
            meta = {}
        else:
            u, E, sig, min_loss = T9.draw_tiny_price(seed)
            game, _, _ = T9.build_two_stage("NN", eps, (u, E, sig))
            meta = {"min_unused_loss": min_loss}
        tbin = f"{TREE_DIR}/{fam}_{kind}_d{d}_e{eps:.5e}.th09tree"
        if not os.path.exists(tbin):
            T9.write_th09_tree(tbin, game, eps)
        res = json.loads(run_cmd([EXACT_EXE, rule, tbin, str(hor), "--deltas", "0.25,0.1,0.01,1e-3,1e-4,1e-5"]))
        res.update({"key": key, "family": fam, "kind": kind, "draw": d, "seed": seed, **meta})
        append_rec(out_path, res)


def run_uc(dry_run=False):
    out_path = f"{DATA_DIR}/uc.jsonl"
    done = load_done(out_path)
    jobs = build_uc_jobs()
    todo = [j for j in jobs if f"{j[0]}|{j[1]}|{j[2]}|{j[4]:.6e}|{j[5]}" not in done]
    print(f"uc: {len(jobs)} total, {len(done)} done, {len(todo)} todo")
    if dry_run:
        return
    os.makedirs(TREE_DIR, exist_ok=True)
    for fam, kind, d, seed, eps, flabel, frule, hor in todo:
        key = f"{fam}|{kind}|{d}|{eps:.6e}|{flabel}"
        if fam == "one_stage":
            game, alone, _ = T9.build_one_stage(kind, eps, T9.draw_one_stage(seed))
        else:
            game, alone, _ = T9.build_two_stage(kind, eps, T9.draw_two_stage(seed))
        ctree = f"{TREE_DIR}/{fam}_{kind}_d{d}_e{eps:.5e}.tree"
        if not os.path.exists(ctree):
            T9.write_cfrtree1(ctree, game)
        diag_path = f"{DATA_DIR}/tmp_{os.getpid()}.diag.csv"
        if os.path.exists(diag_path):
            os.remove(diag_path)
        run_cmd([
            LAB_EXE, "run", "--games", f"file:{ctree}", "--algos", frule, "--est", "full",
            "--steps", str(hor), "--first", "1", "--points", "4", "--nc", "precise",
            "--diag", diag_path, "--diag-every", "1", "--jobs", "1",
        ])
        steps, evs = T9.diag_event_curves(diag_path, game, alone, eps)
        os.remove(diag_path)
        deltas = [0.25, 0.1, 0.01, 1e-3, 1e-4, 1e-5]
        waits, cens = [], []
        for dl in deltas:
            w, c = T9.last_crossing_wait(steps, evs, dl, int(steps[-1]))
            waits.append(w)
            cens.append(c)
        rec = {
            "key": key, "family": fam, "kind": kind, "draw": d, "seed": seed,
            "eps": eps, "fitmin": flabel, "steps": int(steps[-1]), "horizon": hor,
            "deltas": deltas, "wait_last": waits, "cens_last": cens,
            "final_ev_last": float(evs[-1]),
        }
        append_rec(out_path, rec)


def run_sample(dry_run=False, runs=10):
    out_path = f"{DATA_DIR}/sample.jsonl"
    done = load_done(out_path)
    jobs = build_sample_jobs(runs=runs)
    todo = [j for j in jobs if f"{j[0]}|{j[1]}|{j[2]}|{j[4]:.6e}|{j[5]}" not in done]
    print(f"sample: {len(jobs)} total, {len(done)} done, {len(todo)} todo")
    if dry_run:
        return
    os.makedirs(TREE_DIR, exist_ok=True)
    for mode, kind, d, seed, eps, clock, bud, r in todo:
        key = f"{mode}|{kind}|{d}|{eps:.6e}|{clock}"
        game, _, _ = T9.build_one_stage(kind, eps, T9.draw_one_stage(seed))
        tbin = f"{TREE_DIR}/one_stage_{kind}_d{d}_e{eps:.5e}.th09tree"
        if not os.path.exists(tbin):
            T9.write_th09_tree(tbin, game, eps)
        res = json.loads(run_cmd([
            SAMPLE_EXE, mode, tbin, "--clock", clock, "--budget", str(bud),
            "--runs", str(r), "--seed-base", str(1000 * d + 1), "--points", "120",
            "--deltas", "0.25,0.15,0.10,0.05",
        ]))
        res.update({"key": key, "kind": kind, "draw": d, "seed": seed})
        append_rec(out_path, res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["all", "exact", "uc", "sample"], default="all")
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.phase in ("all", "exact"):
        run_exact(args.dry_run)
    if args.phase in ("all", "uc"):
        run_uc(args.dry_run)
    if args.phase in ("all", "sample"):
        run_sample(args.dry_run, runs=args.runs)


if __name__ == "__main__":
    main()
