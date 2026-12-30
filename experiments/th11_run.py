"""Topic T11 runner (1 CPU core via th_slot.py, CUDA_VISIBLE_DEVICES=-1, budget cap <= 0.25 core-hr).

Subcommands:
  python th11_run.py bench          # single-job timing benchmark on used seed 17001
  python th11_run.py t11a-used      # T11-A used-seed diagnostic (17001-17010, eps={1e-1, 1e-1.5, 1e-2}, 5M cap)
  python th11_run.py t11a-fresh     # T11-A fresh test (963000-963011, eps={1e-1, 1e-1.5, 1e-2}, 5M cap)
  python th11_run.py t11a-d9        # optional extra diagnostic on used draw 9 (17009) at eps=1e-3, 5M cap
  python th11_run.py t11b-gapb      # T11-B fresh Gap (b) test (963100-963299, 100 depth-1 + 100 depth-2, 100k)
  python th11_run.py t11b-p2-50m    # T11-B used diagnostic: extend p2-942512 and p2-942953 from 10M -> 50M
"""
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import th08_games as M8  # noqa: E402
import th08_run as R8  # noqa: E402
import th09_games as M9  # noqa: E402
import th11_games as M11  # noqa: E402

HOME = Path("F:/claude-hdd-scratch/theory/T11")
TH09_EXE = Path("F:/claude-hdd-scratch/theory/T09/th09_exact.exe")
TH08_EXE = Path("F:/claude-hdd-scratch/theory/T08/th08_run.exe")
TH11_EXE = HOME / "th11_gapb.exe"
PY = "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"
SLOT = str(HERE / "th_slot.py")

GAPB_FIELDS = [
    ("name", str), ("snap_pass", int), ("passes", int), ("range", float), ("size", float), ("exec_eps", float),
    ("e_final", float), ("e_avg_final", float), ("max_r", float), ("final_r", float),
    ("max_cut", float), ("max_raw_ex", float), ("max_resid", float),
    ("max_ratio_snap", float), ("max_ratio_final", float), ("snap_at_worst_final", float),
    ("growth_max", float), ("growth_same", float),
    ("worst_p", int), ("worst_k", int), ("worst_r2", float), ("worst_nocut", float), ("worst_cut", float),
    ("max_phi_drop", float), ("min_id2_margin", float), ("max_w_ratio", float), ("max_w_ratio_large", float),
    ("nan_flag", int), ("wall_s", float),
]


def _check_stop():
    if (HOME.parent / "STOP").exists():
        raise SystemExit("STOP file present; aborting.")


def _parse_slot_core_s(stderr: str, fallback: float) -> float:
    for line in stderr.splitlines():
        if "core-seconds" in line:
            try:
                return float(line.split("exit")[1].split(",")[1].strip().split()[0])
            except (IndexError, ValueError):
                pass
    return fallback


def _run_slot(cmd, most=600, gb=6):
    _check_stop()
    HOME.mkdir(parents=True, exist_ok=True)
    full = [PY, SLOT, "--who", "T11", "--most", str(most), "--gb", str(gb), "--"] + [str(c) for c in cmd]
    t0 = time.time()
    p = subprocess.run(full, capture_output=True, text=True, encoding="utf-8")
    wall = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"Slot command failed (rc={p.returncode}):\n{p.stderr}\n{p.stdout[-400:]}")
    return p.stdout, p.stderr, _parse_slot_core_s(p.stderr, wall)


def _load_jsonl(path: Path, key_fn):
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                done[key_fn(r)] = r
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def _append_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def run_t11a_batch(cohort: str, seeds, eps_list, horizon: int, stop_below=None):
    """Run all (seed, eps) D_neither_two_stage jobs via a tiny inline Python driver inside one th_slot.py call."""
    out = HOME / f"t11a_{cohort}.jsonl"
    done = _load_jsonl(out, lambda r: (r["seed"], round(float(r["eps"]), 12), r["horizon"]))
    todo = []
    for seed in seeds:
        for eps in eps_list:
            k = (seed, round(float(eps), 12), horizon)
            if k not in done:
                todo.append((seed, float(eps)))
    if not todo:
        print(f"t11a-{cohort}: already complete ({len(done)} rows)", flush=True)
        return

    # Write TH09TREE files first (takes <0.1s)
    tdir = HOME / f"trees_{cohort}"
    tdir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for seed, eps in todo:
        g, _alone = M11.build_d_neither_two_stage(seed, eps)
        tb = tdir / f"d_{seed}_{eps:.6g}.th09"
        M9.write_th09_tree(str(tb), g, eps)
        manifest.append((seed, eps, str(tb), len(g.nodes), len(g.owner), float(g.range)))

    man_file = HOME / f"manifest_{cohort}.json"
    man_file.write_text(json.dumps(manifest), encoding="utf-8")

    # Run all th09_exact.exe invocations sequentially inside ONE th_slot.py slot (fast, minimal overhead)
    sb_args = f"['--stop-below', '{stop_below}']" if stop_below is not None else "[]"
    driver = HOME / f"driver_{cohort}.py"
    driver.write_text(f"""import json, subprocess, sys
manifest = json.load(open({str(man_file)!r}))
exe = {str(TH09_EXE)!r}
out = {str(out)!r}
horizon = {horizon}
cohort = {cohort!r}
sb_args = {sb_args}
with open(out, 'a', encoding='utf-8', newline='\\n') as f:
    for idx, (seed, eps, tb, nnodes, ninfo, rng) in enumerate(manifest, 1):
        p = subprocess.run([exe, 'pdcfr+', tb, str(horizon), '--deltas', '0.1,0.01,1e-3,1e-4', '--print-nc'] + sb_args,
                           capture_output=True, text=True, check=True)
        rec = json.loads(p.stdout.strip())
        rec.update(cohort=cohort, used=(cohort != 'fresh'), seed=seed, eps=eps, nodes=nnodes, infosets=ninfo, range=rng, stop_below={stop_below!r})
        f.write(json.dumps(rec) + '\\n')
        f.flush()
        print(f"[{{idx}}/{{len(manifest)}}] {{cohort}} seed={{seed}} eps={{eps:.4g}} steps={{rec['steps']}} w01={{rec['wait_last'][1]}} cens={{rec['cens_last'][1]}} burst={{rec['max_burst_last']:.3e}}@{{rec['max_burst_step']}} ms={{rec['elapsed_ms']:.0f}}", flush=True)
""", encoding="utf-8")

    stdout, _stderr, core_s = _run_slot([PY, str(driver)], most=600, gb=6)
    print(stdout, end="", flush=True)
    print(f"t11a-{cohort} done: {len(todo)} jobs, {core_s:.2f} core-s", flush=True)


def run_bench():
    run_t11a_batch("bench", [17001], [0.01], 5_000_000)


def run_t11b_gapb():
    out = HOME / "t11b_gapb.jsonl"
    done = _load_jsonl(out, lambda r: r["name"])
    seeds = M11.T11B_D1_SEEDS + M11.T11B_D2_SEEDS
    jobs, meta = [], {}
    for seed in seeds:
        name = f"b-{seed}"
        if name in done:
            continue
        name, depth_cls, eps, model, g, exec_eps = M11.build_t11b_game(seed)
        raw8 = R8.format_job(name, g, "H-tremble", M11.T11B_HORIZON, exec_eps=exec_eps, seed_tag=seed)
        toks = raw8.split()
        toks[1] = str(M11.T11B_SNAP)
        jobs.append(" ".join(toks))
        meta[name] = (seed, depth_cls, eps, model, exec_eps, len(g.nodes), len(g.owner))
    if not jobs:
        print(f"t11b-gapb: already complete ({len(done)} rows)", flush=True)
        return
    jfile = HOME / "t11b_gapb.jobs.txt"
    jfile.write_text("\n".join(jobs) + "\n", encoding="utf-8")
    stdout, _stderr, core_s = _run_slot([str(TH11_EXE), str(jfile)], most=300, gb=6)
    rows = []
    for line in stdout.splitlines():
        toks = line.split()
        if not toks or toks[0] != "JOB":
            continue
        assert len(toks) - 1 == len(GAPB_FIELDS), (len(toks) - 1, len(GAPB_FIELDS))
        rec = {k: fn(v) for (k, fn), v in zip(GAPB_FIELDS, toks[1:])}
        seed, depth_cls, eps, model, exec_eps, nnodes, ninfo = meta[rec["name"]]
        rec.update(seed=seed, depth_cls=depth_cls, eps=eps, model=model, exec_eps=exec_eps, nodes=nnodes, infosets=ninfo)
        rows.append(rec)
    _append_jsonl(out, rows)
    print(f"t11b-gapb done: {len(rows)} jobs, {core_s:.2f} core-s", flush=True)


def run_t11b_p2_50m():
    out = HOME / "t11b_p2_50m.jsonl"
    done = _load_jsonl(out, lambda r: (r["name"], r["passes"]))
    jobs, meta = [], {}
    for seed, amp, name in M11.T11B_P2_USED:
        if (name, 50_000_000) in done:
            continue
        g = M8.offpath_amp_tree(seed, amp=amp)
        jobs.append(R8.format_job(
            name, g, "H-plain", 50_000_000, seed_tag=seed,
            traces=(1_000_000, 10_000_000, 20_000_000, 30_000_000, 40_000_000, 50_000_000),
        ))
        meta[name] = (seed, amp)
    if not jobs:
        print("t11b-p2-50m: already complete", flush=True)
        return
    jfile = HOME / "t11b_p2_50m.jobs.txt"
    jfile.write_text("\n".join(jobs) + "\n", encoding="utf-8")
    stdout, _stderr, core_s = _run_slot([str(TH08_EXE), str(jfile)], most=300, gb=6)
    rows, traces = R8.parse_output(stdout)
    tr_by = {}
    for tr in traces:
        tr_by.setdefault(tr["name"], []).append(tr)
    for r in rows:
        seed, amp = meta[r["name"]]
        r.update(seed=seed, amp=amp, used=True, traces=tr_by.get(r["name"], []))
    _append_jsonl(out, rows)
    print(f"t11b-p2-50m done: {len(rows)} jobs, {core_s:.2f} core-s", flush=True)
    for r in rows:
        print(f"  {r['name']}: e_final={r['e_final']:.6e}, e_avg={r['e_avg_final']:.6e}, flips10p={r['flips_last10p']:.6f}, max_r={r['max_r']:.4f}, wall={r['wall_s']:.2f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "bench":
        run_bench()
    elif cmd == "t11a-used":
        run_t11a_batch("used", M11.T11A_USED_SEEDS, M11.T11A_EPS, M11.T11A_HORIZON, stop_below=1e-6)
    elif cmd == "t11a-d9":
        run_t11a_batch("used_d9", [17009], [0.1, 10.0 ** -1.5, 0.01, 1e-3], M11.T11A_HORIZON, stop_below=None)
    elif cmd == "t11a-fresh":
        run_t11a_batch("fresh", M11.T11A_FRESH_SEEDS, M11.T11A_EPS, M11.T11A_HORIZON, stop_below=1e-7)
    elif cmd == "t11b-gapb":
        run_t11b_gapb()
    elif cmd == "t11b-p2-50m":
        run_t11b_p2_50m()
    else:
        sys.exit(__doc__)
