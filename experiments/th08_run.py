"""Topic T8 Phase B runner (resumable, 1 th_slot.py slot at a time).

    python th08_run.py sanity                 # Phase A: P3-SANITY (4 used slow trees, 5 arms, 1M passes)
    python th08_run.py pilot                  # Phase A: 10-tree pilot (943,900-943,909, H-plain, 200k passes)
    python th08_run.py p1                     # Phase B: P1 (400 trembled games, 942,100-942,499, 100k passes)
    python th08_run.py p2                     # Phase B: P2 (500 offpath-amp trees, 942,500-942,999, 1M passes + top 20 to 10M)
    python th08_run.py p3-main                # Phase B: P3-MAIN (100 tiny-share trees, 943,000-943,099, 5 arms, 200k)
    python th08_run.py p3-guard               # Phase B: P3-GUARD (100 control trees, 943,500-943,599, 5 arms, 100k)

Every Rust execution runs through th_slot.py on ONE slot sequentially so 18C on the RTX 4090 keeps CPU headroom.
Results are stored as resumable JSONL under F:/claude-hdd-scratch/theory/T08/.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import th_games as G  # noqa: E402
import th_pool as P  # noqa: E402
import th08_games as M  # noqa: E402

HOME = Path("F:/claude-hdd-scratch/theory/T08")
EXE = HOME / "th08_run.exe"
PY = "C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe"
SLOT = str(Path(__file__).parent / "th_slot.py")

ARMS = ["H-plain", "H-brake", "H-brake-R", "H-brake-mild", "H-brake-global", "H-kick"]
SANITY_TREES = ["liars-dice-051", "signal-067", "liars-dice-030", "signal-038"]

JOB_FIELDS = [
    ("name", str), ("arm", str), ("passes", int), ("range", float), ("size", float), ("exec_eps", float),
    ("t_solve", int), ("solved", int), ("e_final", float), ("e_avg_final", float), ("e_max_tail", float),
    ("flips_last10p", float), ("brake_triggers", int), ("hit_cap", int), ("max_sym_diff", float),
    ("max_streak", int), ("max_w_ratio", float), ("max_w_ratio_large", float), ("max_s_ratio", float),
    ("max_cut_term", float), ("gap_b_resid", float), ("gap_b_raw_ex", float), ("max_r", float),
    ("final_r", float), ("max_phi_drop", float), ("min_id2_margin", float), ("nan_flag", int), ("wall_s", float),
]


def format_job(name, game, arm, passes, exec_eps=0.0, seed_tag="0", traces=()):
    whole = lambda v: " ".join(map(str, (int(x) for x in v)))
    a = game.A.tocoo()
    parts = [name, arm, str(passes), repr(float(game.range)), repr(float(game.size)), repr(float(exec_eps)), str(seed_tag)]
    for side in game.side:
        parts += [str(side.m), str(side.n), whole(side.parent), whole(side.start), whole(side.count)]
    parts += [str(a.nnz)]
    parts += [f"{int(i)} {int(j)} {float(v)!r}" for i, j, v in zip(a.row, a.col, a.data)]
    for come in game.come:
        c = come.tocoo()
        parts += [str(c.nnz)]
        parts += [f"{int(i)} {int(j)} {float(v)!r}" for i, j, v in zip(c.row, c.col, c.data)]
    parts += [str(len(traces))] + [str(int(t)) for t in traces]
    return " ".join(parts)


def parse_output(stdout):
    rows, traces = [], []
    for line in stdout.splitlines():
        toks = line.split()
        if not toks:
            continue
        if toks[0] == "JOB":
            if len(toks) - 1 != len(JOB_FIELDS):
                raise RuntimeError(f"Expected {len(JOB_FIELDS)} fields, got {len(toks)-1}: {line}")
            row = {k: fn(v) for (k, fn), v in zip(JOB_FIELDS, toks[1:])}
            rows.append(row)
        elif toks[0] == "TRACE":
            traces.append({
                "name": toks[1], "arm": toks[2], "pass": int(toks[3]),
                "e_rel": float(toks[4]), "max_r": float(toks[5]),
            })
    return rows, traces


def run_batch(jobs, tag, most=600, use_slot=True):
    """Run a list of formatted job lines through th08_run.exe (wrapped in th_slot.py). Returns (rows, traces, slot_core_s)."""
    HOME.mkdir(parents=True, exist_ok=True)
    if (HOME.parent / "STOP").exists():
        raise SystemExit("STOP file present; aborting.")
    job_file = HOME / f"{tag}.jobs.txt"
    job_file.write_text("\n".join(jobs) + "\n", encoding="utf-8")
    t0 = time.time()
    cmd = ([PY, SLOT, "--who", "T08", "--most", str(most), "--"] if use_slot else []) + [str(EXE), str(job_file)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    wall = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"th08_run failed (rc={r.returncode}):\n{r.stderr}")
    core_s = wall
    for line in r.stderr.splitlines():
        if "core-seconds" in line:
            try:
                core_s = float(line.split("exit")[1].split(",")[1].strip().split()[0])
            except (IndexError, ValueError):
                pass
    rows, traces = parse_output(r.stdout)
    # Attach batch cpu share proportional to per-job wall_s
    tot_w = sum(row["wall_s"] for row in rows) or 1.0
    for row in rows:
        row["cpu_s"] = core_s * (row["wall_s"] / tot_w)
    return rows, traces, core_s


def load_done(path):
    done = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                done[(rec["name"], rec["arm"], rec.get("passes"))] = rec
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def append_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def run_sanity():
    out = HOME / "p3_sanity.jsonl"
    done = load_done(out)
    jobs, meta = [], []
    for tid in SANITY_TREES:
        game, _ = P.load(tid)
        for arm in ARMS:
            if (tid, arm, 1_000_000) in done:
                continue
            jobs.append(format_job(tid, game, arm, 1_000_000, seed_tag="used", traces=(1000, 10000, 30000, 100000, 200000, 500000, 1000000)))
            meta.append((tid, arm, "used"))
    if jobs:
        rows, traces, core_s = run_batch(jobs, "p3_sanity", most=600)
        tr_by = {}
        for tr in traces:
            tr_by.setdefault((tr["name"], tr["arm"]), []).append(tr)
        for r in rows:
            r["used"] = True
            r["traces"] = tr_by.get((r["name"], r["arm"]), [])
            r["e_200k"] = next((t["e_rel"] for t in r["traces"] if t["pass"] == 200_000), None)
        append_rows(out, rows)
        print(f"sanity done: {len(rows)} jobs, {core_s:.2f} core-s", flush=True)
    else:
        print("sanity already complete", flush=True)


def run_pilot():
    out = HOME / "p3_pilot.jsonl"
    done = load_done(out)
    jobs = []
    seeds = list(range(943_900, 943_910))
    for seed in seeds:
        name = f"tiny-{seed}"
        if (name, "H-plain", 200_000) in done:
            continue
        g = M.tiny_share_tree(seed)
        jobs.append(format_job(name, g, "H-plain", 200_000, seed_tag=seed, traces=(1000, 10000, 50000, 100000, 200000)))
    if jobs:
        rows, traces, core_s = run_batch(jobs, "p3_pilot", most=300)
        tr_by = {}
        for tr in traces:
            tr_by.setdefault((tr["name"], tr["arm"]), []).append(tr)
        for r in rows:
            r["seed"] = int(r["name"].split("-")[1])
            r["traces"] = tr_by.get((r["name"], r["arm"]), [])
        append_rows(out, rows)
        unsolved = sum(1 for r in rows if r["solved"] == 0)
        print(f"pilot done: {len(rows)} jobs, H-plain unsolved {unsolved}/{len(rows)}, {core_s:.2f} core-s", flush=True)
    else:
        print("pilot already complete", flush=True)


def run_p1(chunk=50):
    """P1: 400 trembled games (942,100-942,499; eps=1e-2 for 942,100-942,299, eps=1e-3 for 942,300-942,499; 100k passes)."""
    out = HOME / "p1.jsonl"
    done = load_done(out)
    seeds = list(range(942_100, 942_500))
    todo = []
    for seed in seeds:
        eps = 1e-2 if seed < 942_300 else 1e-3
        name = f"p1-{seed}"
        if (name, "H-tremble", 100_000) in done:
            continue
        todo.append((seed, eps, name))
    for i in range(0, len(todo), chunk):
        batch = todo[i:i + chunk]
        jobs, meta = [], {}
        for seed, eps, name in batch:
            # Mix: depth-1/chance-forced trembled() trees AND multi-step execution-trembled trees
            kind = seed % 4
            if kind == 0:
                base = M.tiny_share_tree(seed, delta_range=(1e-4, 2e-2))
                try:
                    g = M.trembled(base, eps, max_nodes=5000)
                    exec_eps, model = 0.0, "chance-forced"
                except ValueError:
                    g, exec_eps, model = base, eps, "exec-tremble"
            elif kind == 1:
                g, exec_eps, model = M.control_tree(seed), eps, "exec-tremble"
            elif kind == 2:
                base = M.offpath_amp_tree(seed, amp=10.0)
                g, exec_eps, model = base, eps, "exec-tremble"
            else:
                base = G.Game.matrix(M._zero_val_matrix(
                    __import__("numpy").random.default_rng(seed),
                    __import__("numpy").random.default_rng(seed).dirichlet([2.0, 2.0, 2.0]),
                    __import__("numpy").random.default_rng(seed + 1).dirichlet([2.0, 2.0, 2.0]),
                    scale=1.0,
                ), name=f"mat-{seed}")
                g = M.trembled(base, eps)
                exec_eps, model = 0.0, "chance-forced"
            jobs.append(format_job(name, g, "H-tremble", 100_000, exec_eps=exec_eps, seed_tag=seed))
            meta[name] = (seed, eps, model, len(g.nodes))
        rows, _, core_s = run_batch(jobs, f"p1_{i}", most=600)
        for r in rows:
            seed, eps, model, nnodes = meta[r["name"]]
            r.update(seed=seed, eps=eps, model=model, nodes=nnodes)
        append_rows(out, rows)
        print(f"p1 chunk {i//chunk + 1}: {len(rows)} jobs, {core_s:.2f} core-s", flush=True)


def run_p2(chunk=50):
    """P2: 500 offpath_amp_tree games (942,500-942,999, amp in {1, 10, 100}, 1M passes; top 20 re-run to 10M)."""
    out = HOME / "p2.jsonl"
    done = load_done(out)
    amps = [1.0, 10.0, 100.0]
    todo = []
    for seed in range(942_500, 943_000):
        amp = amps[seed % 3]
        name = f"p2-{seed}"
        if (name, "H-plain", 1_000_000) not in done:
            todo.append((seed, amp, name))
    for i in range(0, len(todo), chunk):
        batch = todo[i:i + chunk]
        jobs, meta = [], {}
        for seed, amp, name in batch:
            g = M.offpath_amp_tree(seed, amp=amp)
            jobs.append(format_job(name, g, "H-plain", 1_000_000, seed_tag=seed))
            meta[name] = (seed, amp)
        rows, _, core_s = run_batch(jobs, f"p2_{i}", most=900)
        for r in rows:
            seed, amp = meta[r["name"]]
            r.update(seed=seed, amp=amp, stage="1M")
        append_rows(out, rows)
        print(f"p2 1M chunk {i//chunk + 1}: {len(rows)} jobs, {core_s:.2f} core-s", flush=True)

    # Top 20 hardest by (e_final, max_r) to 10M passes
    done = load_done(out)
    rows_1m = [r for r in done.values() if r.get("passes") == 1_000_000]
    top20 = sorted(rows_1m, key=lambda r: (r["e_final"], r["max_r"]), reverse=True)[:20]
    todo10 = []
    for r in top20:
        if (r["name"], "H-plain", 10_000_000) not in done:
            todo10.append((r["seed"], r["amp"], r["name"]))
    for i in range(0, len(todo10), 5):
        batch = todo10[i:i + 5]
        jobs, meta = [], {}
        for seed, amp, name in batch:
            g = M.offpath_amp_tree(seed, amp=amp)
            jobs.append(format_job(name, g, "H-plain", 10_000_000, seed_tag=seed))
            meta[name] = (seed, amp)
        rows, _, core_s = run_batch(jobs, f"p2_10m_{i}", most=900)
        for r in rows:
            seed, amp = meta[r["name"]]
            r.update(seed=seed, amp=amp, stage="10M")
        append_rows(out, rows)
        print(f"p2 10M chunk {i//5 + 1}: {len(rows)} jobs, {core_s:.2f} core-s", flush=True)


def run_p3(cohort, seeds, passes, chunk=25):
    out = HOME / f"{cohort}.jsonl"
    done = load_done(out)
    todo = []
    for seed in seeds:
        name = f"{cohort}-{seed}"
        miss = [arm for arm in ARMS if (name, arm, passes) not in done]
        if miss:
            todo.append((seed, name, miss))
    for i in range(0, len(todo), chunk):
        batch = todo[i:i + chunk]
        jobs = []
        for seed, name, miss in batch:
            g = M.tiny_share_tree(seed) if cohort == "p3_main" else M.control_tree(seed)
            for arm in miss:
                jobs.append(format_job(name, g, arm, passes, seed_tag=seed))
        rows, _, core_s = run_batch(jobs, f"{cohort}_{i}", most=900)
        for r in rows:
            r["seed"] = int(r["name"].split("-")[-1])
        append_rows(out, rows)
        print(f"{cohort} chunk {i//chunk + 1}: {len(rows)} jobs, {core_s:.2f} core-s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    if cmd == "sanity":
        run_sanity()
    elif cmd == "pilot":
        run_pilot()
    elif cmd == "p1":
        run_p1()
    elif cmd == "p2":
        run_p2()
    elif cmd == "p3-main":
        run_p3("p3_main", range(943_000, 943_100), 200_000)
    elif cmd == "p3-guard":
        run_p3("p3_guard", range(943_500, 943_600), 100_000)
    else:
        sys.exit(__doc__)
