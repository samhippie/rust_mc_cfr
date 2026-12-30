"""Theory Batch 2 T9: Phase A unit tests and trial-seed 945,900 crossover/timing/UC-fitmin gate.

NEVER touches test seeds (944,000-945,899). Uses ONLY TRIAL_SEED = 945,900.

Run via th_slot.py:
    python code/rust_mc_cfr-lab/experiments/th_slot.py --who T09 --most 600 -- \
        C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe code/rust_mc_cfr-lab/experiments/th09_tests.py
"""
import json
import os
import subprocess
import sys

import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import th_games as G
import th09_games as T9

EXACT_EXE = "F:/claude-hdd-scratch/theory/T09/th09_exact.exe"
SAMPLE_EXE = "F:/claude-hdd-scratch/theory/T09/th09_sample.exe"
LAB_EXE = "F:/claude-hdd-scratch/theory/bin/lab-edf5768.exe"
OUT_DIR = "F:/claude-hdd-scratch/theory/T09/phase_a_tests"

MODE_TO_LAB = {
    "cfr_es": ("cfr", "es"),
    "cfr_esb": ("cfr", "es+even:opp/predict"),
    "dcfr_esb": ("dcfr:2:0.5:1", "es+even:opp/predict"),
    "plus_es": ("plus", "es"),
    "cfr_os": ("cfr", "os:0.6"),
}


def run_cmd(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {' '.join(cmd)}\nSTDERR: {r.stderr}\nSTDOUT: {r.stdout[:500]}")
    return r.stdout


def test_exact_crosscheck():
    print("\n=== 1. Exact cross-check: th09_exact.exe vs th_games.run() vs lab-edf5768.exe (seed 945900) ===")
    os.makedirs(OUT_DIR, exist_ok=True)
    parts1 = T9.draw_one_stage(T9.TRIAL_SEED)
    parts2 = T9.draw_two_stage(T9.TRIAL_SEED)
    cases = [
        ("os_split", *T9.build_one_stage("split", 0.01, parts1), 0.01),
        ("os_both", *T9.build_one_stage("both", 0.01, parts1), 0.01),
        ("os_one", *T9.build_one_stage("one", 0.01, parts1), 0.01),
        ("os_neither", *T9.build_one_stage("neither", 0.01, parts1), 0.01),
        ("ts_EN", *T9.build_two_stage("EN", 0.01, parts2), 0.01),
        ("ts_D_ev", *T9.build_two_stage("D_event_only_s2", 0.01, parts2), 0.01),
        ("ts_D_cp", *T9.build_two_stage("D_coupled_s2", 0.01, parts2), 0.01),
    ]
    all_ok = True
    horizon = 200
    for name, game, alone, _, eps in cases:
        tbin = f"{OUT_DIR}/{name}.th09tree"
        ctree = f"{OUT_DIR}/{name}.tree"
        ccsv = f"{OUT_DIR}/{name}.curve.csv"
        T9.write_th09_tree(tbin, game, eps)
        T9.write_cfrtree1(ctree, game)

        for rule_cli, th_rule_key in [("cfr+", "plus"), ("pdcfr+", "pdcfr+")]:
            out = run_cmd([EXACT_EXE, rule_cli, tbin, str(horizon), "--print-nc", "--curve-csv", ccsv])
            res = json.loads(out)
            st = G.run(game, G.RULES[th_rule_key], horizon, exact=False)
            nc_avg_py, nc_last_py = st.errors()
            ev_avg_py = float(alone.nash_conv(game.plans(st.average())) / eps)
            ev_last_py = float(alone.nash_conv(game.plans(st.current())) / eps)
            lab_res = G.lab_run([f"file:{ctree}"], G.RULES[th_rule_key], horizon, [horizon])[f"file:{ctree}"][-1]
            nc_avg_lab, nc_last_lab = float(lab_res[1]), float(lab_res[2])

            d_py = max(
                abs(res["final_nc_avg"] - nc_avg_py),
                abs(res["final_nc_last"] - nc_last_py),
                abs(res["final_ev_avg"] - ev_avg_py),
                abs(res["final_ev_last"] - ev_last_py),
            )
            d_lab = max(
                abs(res["final_nc_avg"] - nc_avg_lab),
                abs(res["final_nc_last"] - nc_last_lab),
            )
            ok = (d_py <= 1e-9) and (d_lab <= 1e-9)
            all_ok &= ok
            print(
                f"  [{'OK' if ok else 'FAIL'}] {name:10s} {rule_cli:6s} | "
                f"max|exact-py|={d_py:.2e}  max|exact-lab|={d_lab:.2e} | "
                f"ev_last={res['final_ev_last']:.6e} ({res['elapsed_ms']:.1f}ms)"
            )
            if not ok:
                print(f"    exact: nc=({res['final_nc_avg']:.12e},{res['final_nc_last']:.12e}) ev=({res['final_ev_avg']:.12e},{res['final_ev_last']:.12e})")
                print(f"    py:    nc=({nc_avg_py:.12e},{nc_last_py:.12e}) ev=({ev_avg_py:.12e},{ev_last_py:.12e})")
                print(f"    lab:   nc=({nc_avg_lab:.12e},{nc_last_lab:.12e})")
    return all_ok


def test_sample_crosscheck():
    print("\n=== 2. Sample cross-check: th09_sample.exe vs lab-edf5768.exe (seed 945900, equal traversals) ===")
    parts1 = T9.draw_one_stage(T9.TRIAL_SEED)
    # Test on 'neither' at eps=0.0316 (plus 'split' for cfr_es and cfr_esb)
    all_ok = True
    for kind, eps in [("neither", 0.0316), ("split", 0.0316)]:
        game, _, _ = T9.build_one_stage(kind, eps, parts1)
        tbin = f"{OUT_DIR}/sc_{kind}.th09tree"
        ctree = f"{OUT_DIR}/sc_{kind}.tree"
        T9.write_th09_tree(tbin, game, eps)
        T9.write_cfrtree1(ctree, game)
        trav = 2000  # traversals per player (so lab --steps = 2*trav = 4000)
        runs = 16
        for mode in ("cfr_es", "cfr_esb", "dcfr_esb", "plus_es", "cfr_os"):
            if kind == "split" and mode not in ("cfr_es", "cfr_esb", "cfr_os"):
                continue
            out = run_cmd([
                SAMPLE_EXE, mode, tbin, "--clock", "traversals", "--budget", str(trav),
                "--runs", str(runs), "--seed-base", "1", "--points", "20", "--first", "100",
            ])
            sres = json.loads(out)
            s_mean = sres["mean_nc_avg"][-1]
            s_se = sres["se_nc_avg"][-1]

            algo, est = MODE_TO_LAB[mode]
            # lab-edf5768 --steps counts total sampled traversals (both players combined)
            lout = run_cmd([
                LAB_EXE, "run", "--games", f"file:{ctree}", "--algos", algo, "--est", est,
                "--seeds", f"1-{runs}", "--steps", str(2 * trav), "--first", str(2 * trav),
                "--points", "1", "--jobs", "1",
            ])
            head, *rows = [ln.split(",") for ln in lout.strip().splitlines()]
            l_vals = [float(dict(zip(head, r))["nash_conv"]) for r in rows]
            l_mean = float(np.mean(l_vals))
            l_se = float(np.std(l_vals, ddof=1) / np.sqrt(len(l_vals)))
            comb_se = float(np.sqrt(s_se ** 2 + l_se ** 2))
            z = abs(s_mean - l_mean) / max(comb_se, 1e-12)
            ok = z < 1.5
            # Note: also flag exact match (if identical RNG/order) vs statistical match
            all_ok &= ok
            print(
                f"  [{'OK' if ok else 'FAIL'}] {kind:7s} {mode:8s} | "
                f"th09={s_mean:.5f}±{s_se:.5f}  lab={l_mean:.5f}±{l_se:.5f}  "
                f"|Δ|/SE={z:.2f}  ({sres['ns_per_node']:.1f} ns/node, {sres['mean_nodes'][-1]/trav:.2f} nodes/trav)"
            )
    return all_ok


def test_crossover_and_timing():
    print("\n=== 3. Trial seed 945900 crossover & nodes/traversal check (one_stage: both, one, neither) ===")
    parts1 = T9.draw_one_stage(T9.TRIAL_SEED)
    eps_list = [0.1, 10.0 ** -1.5, 0.01, 10.0 ** -2.5]
    deltas = [0.25, 0.15, 0.10]
    runs = 10

    table_rows = []
    # Check cfr_es and cfr_os across eps on both, one, neither
    for mode in ("cfr_es", "cfr_os", "cfr_esb", "dcfr_esb", "plus_es"):
        if mode in ("cfr_esb", "dcfr_esb", "plus_es"):
            subfams = ("neither",)
        else:
            subfams = ("both", "one", "neither")
        for kind in subfams:
            waits_by_delta = {d: [] for d in deltas}
            cens_by_delta = {d: [] for d in deltas}
            npt_list = []
            ns_list = []
            ms_list = []
            for eps in eps_list:
                game, _, _ = T9.build_one_stage(kind, eps, parts1)
                tbin = f"{OUT_DIR}/xo_{kind}_{eps:.5f}.th09tree"
                T9.write_th09_tree(tbin, game, eps)
                # Budget scaled conservatively to avoid censoring at delta=0.25 and 0.15
                if kind == "both":
                    bud = int(max(4000, round(600.0 / eps)))
                elif mode in ("cfr_esb", "dcfr_esb"):
                    bud = int(max(4000, round(25.0 / (eps * eps))))
                elif mode == "cfr_os":
                    bud = int(max(6000, round(100.0 / (eps * eps))))
                else:
                    bud = int(max(4000, round(50.0 / (eps * eps))))
                bud = min(bud, 12_000_000)
                out = run_cmd([
                    SAMPLE_EXE, mode, tbin, "--clock", "traversals", "--budget", str(bud),
                    "--runs", str(runs), "--seed-base", "100", "--points", "120",
                    "--deltas", "0.25,0.15,0.10",
                ])
                res = json.loads(out)
                npt = res["mean_nodes"][-1] / res["mean_trav"][-1]
                npt_list.append(npt)
                ns_list.append(res["ns_per_node"])
                ms_list.append(res["total_step_ms"])
                for di, d in enumerate(deltas):
                    waits_by_delta[d].append(res["lc_trav"][di])
                    cens_by_delta[d].append(res["lc_cens"][di])

            # Compute full-span slope (0.1 -> 0.00316) and final half-decade slope (0.01 -> 0.00316)
            log_inv_e = np.log10(1.0 / np.array(eps_list))
            row = {"mode": mode, "kind": kind, "npt": npt_list, "ns_per_node": float(np.mean(ns_list)), "ms": ms_list}
            parts_str = []
            for d in deltas:
                w = waits_by_delta[d]
                c = cens_by_delta[d]
                s_full = (np.log10(w[3]) - np.log10(w[0])) / (log_inv_e[3] - log_inv_e[0])
                s_last = (np.log10(w[3]) - np.log10(w[2])) / (log_inv_e[3] - log_inv_e[2])
                ctag = "".join("*" if x else "." for x in c)
                row[f"d{d}"] = {"waits": w, "cens": c, "s_full": float(s_full), "s_last": float(s_last)}
                parts_str.append(f"δ={d:.2f}: full={s_full:.2f} last={s_last:.2f} [{','.join(f'{int(x)}' for x in w)}] {ctag}")
            table_rows.append(row)
            print(f"  {mode:8s} {kind:7s} | npt={[round(x,2) for x in npt_list]} ns/n={np.mean(ns_list):4.1f} ms={[round(x,0) for x in ms_list]}")
            for ps in parts_str:
                print(f"      {ps}")

    # Save JSON summary
    with open(f"{OUT_DIR}/crossover_945900.json", "w", encoding="utf-8") as f:
        json.dump(table_rows, f, indent=2)
    return table_rows


def test_uc_fitmin():
    print("\n=== 4. Quick UC /fitmin:1e-9 vs /fitmin:1e-13 check on split at eps=1e-4 (seed 945900) ===")
    parts1 = T9.draw_one_stage(T9.TRIAL_SEED)
    eps = 1e-4
    game, alone, _ = T9.build_one_stage("split", eps, parts1)
    ctree = f"{OUT_DIR}/uc_split_1e-4.tree"
    T9.write_cfrtree1(ctree, game)

    out = {}
    for label, rule in [("fitmin_1e-9", T9.UC_DEFAULT), ("fitmin_1e-13", T9.UC_FITMIN13)]:
        diag_path = f"{OUT_DIR}/uc_{label}.diag.csv"
        if os.path.exists(diag_path):
            os.remove(diag_path)
        steps_cap = 1000
        lout = run_cmd([
            LAB_EXE, "run", "--games", f"file:{ctree}", "--algos", rule, "--est", "full",
            "--steps", str(steps_cap), "--first", "1", "--points", "10", "--nc", "precise",
            "--diag", diag_path, "--diag-every", "1", "--jobs", "1",
        ])
        steps, evs = T9.diag_event_curves(diag_path, game, alone, eps)
        w01, c01 = T9.last_crossing_wait(steps, evs, 0.01, steps[-1])
        w1e4, c1e4 = T9.last_crossing_wait(steps, evs, 1e-4, steps[-1])
        w1e5, c1e5 = T9.last_crossing_wait(steps, evs, 1e-5, steps[-1])
        # Count rows where evs is below 1e-12 vs restarts
        out[label] = {
            "steps": int(steps[-1]),
            "w01": [w01, c01], "w1e4": [w1e4, c1e4], "w1e5": [w1e5, c1e5],
            "final_ev": float(evs[-1]),
        }
        print(
            f"  UC {label:12s} | steps={steps[-1]}  "
            f"w(1e-2)={w01}{'*' if c01 else ''}  w(1e-4)={w1e4}{'*' if c1e4 else ''}  "
            f"w(1e-5)={w1e5}{'*' if c1e5 else ''}  final_ev={evs[-1]:.3e}"
        )
        # Keep disk clean after reading
        if os.path.exists(diag_path):
            os.remove(diag_path)
    with open(f"{OUT_DIR}/uc_fitmin_945900.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def test_exact_two_stage_probe():
    print("\n=== 5. Two-stage PDCFR+ pass-by-pass probe on seed 945900 (eps=0.1, 0.0316, 0.01) ===")
    parts2 = T9.draw_two_stage(T9.TRIAL_SEED)
    eps_list = [0.1, 10.0 ** -1.5, 0.01]
    out = {}
    for kind in T9.TWO_STAGE_SUBFAMILIES:
        out[kind] = []
        for eps in eps_list:
            game, _, x = T9.build_two_stage(kind, eps, parts2)
            tbin = f"{OUT_DIR}/probe_{kind}_{eps:.5f}.th09tree"
            T9.write_th09_tree(tbin, game, eps)
            hor = 250000 if eps == 0.01 else 60000
            if kind in ("EN", "NE"):
                hor = min(hor, 100000)
            res = json.loads(run_cmd([EXACT_EXE, "pdcfr+", tbin, str(hor), "--deltas", "0.01,1e-4,1e-5"]))
            d_wait = None
            if not res["cens_last"][1] and not res["cens_last"][2]:
                d_wait = res["wait_last"][2] - res["wait_last"][1]
            out[kind].append({
                "eps": eps, "w01": res["wait_last"][0], "w1e4": res["wait_last"][1],
                "w1e5": res["wait_last"][2], "cens": res["cens_last"],
                "digit": d_wait, "elapsed_ms": res["elapsed_ms"], "final_ev": res["final_ev_last"],
            })
        ws = [f"{r['w01']}{'*' if r['cens'][0] else ''}" for r in out[kind]]
        ds = [f"{r['digit']}" if r['digit'] is not None else f">{r['w1e5']}" for r in out[kind]]
        tms = [round(r["elapsed_ms"], 1) for r in out[kind]]
        s_dig = ""
        if out[kind][0]["digit"] and out[kind][2]["digit"]:
            s_dig = f"  slope_digit(0.1->0.01)={np.log10(out[kind][2]['digit']/out[kind][0]['digit']):.2f}"
        print(f"  {kind:15s} | w(0.01)={ws}  digit(1e-4->1e-5)={ds}  ms={tms}{s_dig}")
    with open(f"{OUT_DIR}/two_stage_probe_945900.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


def main():
    ok1 = test_exact_crosscheck()
    ok2 = test_sample_crosscheck()
    xo = test_crossover_and_timing()
    uc = test_uc_fitmin()
    ts = test_exact_two_stage_probe()
    print(f"\nSUMMARY: exact_crosscheck={'PASS' if ok1 else 'FAIL'}, sample_crosscheck={'PASS' if ok2 else 'FAIL'}")


if __name__ == "__main__":
    main()
