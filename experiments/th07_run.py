"""Theory Batch 2 (T7): Complete, resumable Phase B runner (plus reusable helpers for Phase A dry run).

All heavy runs are meant to be invoked through `th_slot.py --who T07 --most <SECS> --`.
Test seeds (940,000-941,799) are REFUSED unless `--confirm-phase-b` is explicitly passed.

Sub-commands:
  python th07_run.py --confirm-phase-b <A1|A2|A3|B1|B2|C|all>
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import th02_games as W
import th03_law as T3
import th05_free as T5
import th07_games as G7
import th07_read as R7
import th_games as G

HOME = Path("F:/claude-hdd-scratch/theory/T07")
LAB_EXE = Path("F:/claude-hdd-scratch/theory/bin/lab-edf5768.exe")
SAMPLER_EXE = HOME / "th07_sampler.exe"
T03_EXE = Path("F:/claude-hdd-scratch/theory/T03/run.exe")
T05_EXE = Path("F:/claude-hdd-scratch/theory/T05/run.exe")
IDLE = 0x40

UC_ALGO = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
HALF_RULE = T5.HALF
PLUS_RULE = G.RULES["plus"]


# ---------------------------------------------------------------------------- sampler helpers


def write_sampler_bin(game: G.Game, path: Path) -> None:
    """Serialize Game to th07_sampler.exe binary format."""
    kind = game.nodes["kind"].astype("<i4")
    count = game.nodes["edges"].astype("<i4")
    first = (np.cumsum(count) - count).astype("<i4")
    n0, n1 = game.side[0].n, game.side[1].n
    seq = np.zeros(len(kind), dtype="<i4")
    inner = kind > 1
    seq[inner] = game.step[first[inner]] + np.where(kind[inner] == 3, n0, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        for arr, dt in (
            ([len(kind), len(game.child), n0 + n1, 0], "<i4"),
            (kind, "<i4"),
            (first, "<i4"),
            (count, "<i4"),
            (seq, "<i4"),
            (game.child, "<i4"),
            (np.where(kind == 0, game.nodes["value"], 0.0), "<f8"),
            (game.prob, "<f8"),
        ):
            f.write(np.asarray(arr, dt).tobytes())


def normalize_sampler_sums(game: G.Game, raw_vec: np.ndarray) -> list[np.ndarray]:
    """Convert cumulative strategy sum vector [n0 + n1] into plans [x0, x1].
    Falls back to uniform strategy on zero-reach infosets."""
    n0 = game.side[0].n
    raw_pair = (raw_vec[:n0], raw_vec[n0:])
    sigmas = []
    for p, side in enumerate(game.side):
        s = raw_pair[p]
        sig = np.ones(side.n, dtype=float)
        if side.m > 0:
            totals = np.add.reduceat(s[1:], side.start - 1)
            rep_tot = np.repeat(totals, side.count)
            rep_uni = 1.0 / np.repeat(side.count, side.count)
            sig[1:] = np.where(rep_tot > 0.0, s[1:] / np.maximum(rep_tot, 1e-300), rep_uni)
        sigmas.append(sig)
    return game.plans(sigmas)


def run_sampler(mode: str, game: G.Game, traversals: int, seeds: list[int],
                tag: str = "tmp", timeout: float | None = None) -> tuple[list[list[np.ndarray]], float, bool]:
    """Run th07_sampler.exe. Returns (list_of_plan_pairs, wall_s, censored)."""
    HOME.mkdir(parents=True, exist_ok=True)
    in_path = HOME / f"smp_{tag}.bin"
    out_path = HOME / f"smp_{tag}.out"
    write_sampler_bin(game, in_path)
    t0 = time.perf_counter()
    try:
        r = subprocess.run(
            [str(SAMPLER_EXE), mode, str(in_path), str(out_path), str(traversals), *map(str, seeds)],
            capture_output=True, text=True, creationflags=IDLE, timeout=timeout,
        )
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            raise RuntimeError(f"th07_sampler failed ({mode}): {r.stderr}")
        data = np.fromfile(out_path, dtype="<f8").reshape(len(seeds), game.side[0].n + game.side[1].n)
        plans = [normalize_sampler_sums(game, data[i]) for i in range(len(seeds))]
        return plans, wall, False
    except subprocess.TimeoutExpired:
        return [], time.perf_counter() - t0, True
    finally:
        for p in (in_path, out_path):
            if p.exists():
                p.unlink()


# ---------------------------------------------------------------------------- lab & T03/T05 runners


def run_lab_full(tree_path: Path, algo: str, steps: int, stop_abs: float | None = None,
                 first: int | None = None, points: int = 1, nc: str = "precise",
                 timeout: float | None = None) -> tuple[pd.DataFrame | None, float, bool]:
    """Run lab-edf5768.exe full-width pass solver on a tree file."""
    cmd = [
        str(LAB_EXE), "run",
        "--games", f"file:{tree_path}",
        "--algos", algo,
        "--est", "full",
        "--steps", str(steps),
        "--first", str(first if first is not None else steps),
        "--points", str(points),
        "--nc", nc,
        "--jobs", "1",
    ]
    if stop_abs is not None:
        cmd += ["--stop", f"{stop_abs:.12g}"]
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, creationflags=IDLE, timeout=timeout)
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            raise RuntimeError(f"lab failed ({algo}): {r.stderr[:400]}")
        df = pd.read_csv(io.StringIO(r.stdout), comment="#")
        return df, wall, False
    except subprocess.TimeoutExpired:
        return None, time.perf_counter() - t0, True


def run_lab_sampled(tree_path: Path, algo: str, est: str, batch: str, touches: int,
                    seeds: list[int], first: int = 1_000_000, points: int = 1,
                    timeout: float | None = None) -> tuple[pd.DataFrame | None, float, bool]:
    cmd = [
        str(LAB_EXE), "run",
        "--games", f"file:{tree_path}",
        "--algos", algo,
        "--est", est,
        "--batch", batch,
        "--touches", str(touches),
        "--first", str(first),
        "--points", str(points),
        "--seeds", ",".join(map(str, seeds)),
        "--jobs", "1",
    ]
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, creationflags=IDLE, timeout=timeout)
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            raise RuntimeError(f"lab sampled failed ({algo}): {r.stderr[:400]}")
        df = pd.read_csv(io.StringIO(r.stdout), comment="#")
        return df, wall, False
    except subprocess.TimeoutExpired:
        return None, time.perf_counter() - t0, True


def run_t03(game: G.Game, passes: int, states: list[int], ends: list[int],
            tag: str = "tmp", timeout: float | None = None) -> tuple[dict[str, Any] | None, float, bool]:
    """Run T03/run.exe using T07's scratch folder (never writes to T03/)."""
    HOME.mkdir(parents=True, exist_ok=True)
    job = dict(name=tag, game=game, passes=passes, states=states, ends=ends)
    txt = HOME / f"t03_{tag}.txt"
    bin_ = HOME / f"t03_{tag}.bin"
    txt.write_text(T3._text(job))
    t0 = time.perf_counter()
    try:
        r = subprocess.run([str(T03_EXE), str(txt), str(bin_)], capture_output=True, text=True, creationflags=IDLE, timeout=timeout)
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            raise RuntimeError(f"T03 run failed: {r.stderr[:400]}")
        z = np.fromfile(bin_)
        n = [side.n for side in game.side]
        q = z.reshape(len(states), -1)
        c = np.cumsum([1, *n, *n])
        win = np.array([[float(v) for v in line.split()[1:]] for line in r.stdout.splitlines()])
        return dict(t=q[:, 0], R=[q[:, c[0]:c[1]], q[:, c[1]:c[2]]], G=[q[:, c[2]:c[3]], q[:, c[3]:c[4]]], win=win), wall, False
    except subprocess.TimeoutExpired:
        return None, time.perf_counter() - t0, True
    finally:
        for p in (txt, bin_):
            if p.exists():
                p.unlink()


def run_t05(games: list[G.Game], jobs: list[tuple], tag: str = "tmp",
            timeout: float | None = None) -> tuple[list[dict[int, tuple]] | None, float, bool]:
    """Run T05/run.exe using T07's scratch folder (never writes to T05/)."""
    HOME.mkdir(parents=True, exist_ok=True)
    fg = HOME / f"t05_{tag}.games"
    fj = HOME / f"t05_{tag}.jobs"
    fo = HOME / f"t05_{tag}.out"
    with open(fg, "wb") as f:
        def put(*all_):
            for a in all_:
                arr = np.asarray(a)
                f.write(np.asarray(arr, "<f8" if arr.dtype.kind == "f" else "<i8").tobytes())
        put([len(games)])
        for game in games:
            for side, q in zip(game.side, game.plans(game.uniform())):
                put([side.m, side.n], side.parent, side.count, np.asarray(q, float))
            A = game.A.tocoo()
            put([A.nnz], A.row, A.col, A.data)
    dash = lambda v: "-" if v is None else repr(float(v))
    fj.write_text("\n".join(
        f"{g} {dash(r.alpha)} {dash(r.beta)} {float(r.gamma)} {int(r.floor)} {float(r.theta)} | "
        f"{float(share)!r} {float(until)} {float(fall)} | {' '.join(map(str, at))}"
        for g, r, share, until, fall, at in jobs
    ))
    t0 = time.perf_counter()
    try:
        r = subprocess.run([str(T05_EXE), str(fg), str(fj), str(fo)], capture_output=True, text=True, creationflags=IDLE, timeout=timeout)
        wall = time.perf_counter() - t0
        if r.returncode != 0:
            raise RuntimeError(f"T05 run failed: {r.stderr[:400]}")
        data = np.fromfile(fo, "<f8")
        out, k = [], 0
        for g, *_, at in jobs:
            entry = {t: ([], [], []) for t in at}
            for t in at:
                for side in games[g].side:
                    for pair in entry[t]:
                        pair.append(data[k:k + side.n].copy())
                        k += side.n
            out.append(entry)
        assert k == len(data)
        return out, wall, False
    except subprocess.TimeoutExpired:
        return None, time.perf_counter() - t0, True
    finally:
        for p in (fg, fj, fo):
            if p.exists():
                p.unlink()


# ---------------------------------------------------------------------------- ways() with runtime lift assertion


def verified_ways(game: G.Game, sigma: list[np.ndarray], lot: int) -> dict[str, tuple[G.Game, list[np.ndarray]]]:
    """Call W.ways() and assert nash_conv(lift(new, old, sigma)) < 1e-12 * range on EVERY rewritten tree."""
    ws = W.ways(game, sigma, lot)
    for wname, (new, sig_new) in ws.items():
        nc = new.nash_conv(new.plans(sig_new))
        tol = 1e-12 * max(new.range, 1e-12)
        if nc >= tol:
            raise AssertionError(f"lift round-trip failed on {game.name}/{wname}: nash_conv={nc:.3e} >= {tol:.3e}")
    return ws


# ---------------------------------------------------------------------------- Phase B sub-part runners


def _append_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    df = pd.DataFrame(rows)
    header = not path.exists()
    df.to_csv(path, mode="a", header=header, index=False, lineterminator="\n")


def _done_set(path: Path, col: str = "tree") -> set[str]:
    if not path.exists():
        return set()
    return set(pd.read_csv(path, usecols=[col])[col].astype(str))


def run_part_a1(suite_a: list) -> None:
    out_path = HOME / "part_a_small.csv"
    done = _done_set(out_path)
    for g, _, s, rot, meta in suite_a:
        if g.name in done:
            continue
        tpath = G7.TREE_DIR / f"{g.name}.tree"
        if not tpath.exists():
            g.save(str(tpath))
        rows = []
        for rule_label, algo in (("CFR+", "plus"), ("DCFR", "dcfr")):
            df, wall, cens = run_lab_full(tpath, algo, 10_000, first=10_000, points=1, nc="precise", timeout=180)
            last_err = float(df["nash_conv_last"].iloc[-1] / g.range) if (df is not None and not df.empty) else np.nan
            avg_err = float(df["nash_conv"].iloc[-1] / g.range) if (df is not None and not df.empty) else np.nan
            rows.append({
                "tree": g.name, "family": meta["family"], "nodes": len(g.nodes), "rotations": rot,
                "rule": rule_label, "last_err_10k": last_err, "avg_err_10k": avg_err, "wall_s": wall, "censored": cens,
            })
        df_uc, wall_uc, cens_uc = run_lab_full(tpath, UC_ALGO, 10_000, stop_abs=1e-10 * g.range, first=100, points=4, nc="precise", timeout=180)
        uc_err = float(min(df_uc["nash_conv"].iloc[-1], df_uc["nash_conv_last"].iloc[-1]) / g.range) if (df_uc is not None and not df_uc.empty) else np.nan
        uc_steps = int(df_uc["steps"].iloc[-1]) if (df_uc is not None and not df_uc.empty) else -1
        rows.append({
            "tree": g.name, "family": meta["family"], "nodes": len(g.nodes), "rotations": rot,
            "rule": "UC", "last_err_10k": uc_err, "avg_err_10k": uc_err, "uc_steps": uc_steps, "wall_s": wall_uc, "censored": cens_uc,
        })
        _append_rows(out_path, rows)


def run_part_a2() -> None:
    out_path = HOME / "part_a_large.csv"
    done = _done_set(out_path)
    suite = G7.build_suite_part_a_large(G7.TEST_A_LARGE_BASE)
    for g, meta in suite:
        if g.name in done:
            continue
        tpath = G7.TREE_DIR / f"{g.name}.tree"
        if not tpath.exists():
            g.save(str(tpath))
        df100, w100, c100 = run_lab_full(tpath, "dcfr", 100, first=100, points=1, nc="precise", timeout=300)
        dfc100, wc100, cc100 = run_lab_full(tpath, "plus", 100, first=100, points=1, nc="precise", timeout=300)
        df5000, w5000, c5000 = run_lab_full(tpath, "dcfr", 5000, first=5000, points=1, nc="precise", timeout=900)
        dfuc, wuc, cuc = run_lab_full(tpath, UC_ALGO, 5000, stop_abs=1e-10 * g.range, first=100, points=2, nc="precise", timeout=900)
        _append_rows(out_path, [{
            "tree": g.name, "family": meta["family"], "nodes": len(g.nodes),
            "dcfr_100_err": float(df100["nash_conv_last"].iloc[-1] / g.range) if df100 is not None else np.nan,
            "cfrp_100_err": float(dfc100["nash_conv_last"].iloc[-1] / g.range) if dfc100 is not None else np.nan,
            "dcfr_5000_err": float(df5000["nash_conv_last"].iloc[-1] / g.range) if df5000 is not None else np.nan,
            "uc_5000_err": float(min(dfuc["nash_conv"].iloc[-1], dfuc["nash_conv_last"].iloc[-1]) / g.range) if dfuc is not None else np.nan,
            "wall_dcfr100": w100, "wall_cfrp100": wc100, "wall_dcfr5000": w5000, "wall_uc": wuc,
            "censored_100": c100, "censored_5000": c5000, "censored_uc": cuc,
        }])


def _foretell_with_timeout(game_path: Path, state_path: Path, out_json: Path, timeout_s: float = 60.0) -> tuple[float | None, bool, str]:
    """Run th03_law.foretell in a subprocess with hard timeout so high-rotation trees cannot hang."""
    code = (
        "import json, sys, numpy as np; "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r}); "
        "import th_games as G, th03_law as T3; "
        f"g = G.Game.load({str(game_path)!r}); "
        f"z = np.load({str(state_path)!r}); "
        "D = dict(R=[z['R0'], z['R1']], G=[z['G0'], z['G1']]); "
        "f = T3.foretell(g, D, 0, 1000, [86603]); "
        f"open({str(out_json)!r}, 'w').write(json.dumps({{'ok': bool(f), 'avg': float(f[0]['average']) if f else None}}))"
    )
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, creationflags=IDLE, timeout=timeout_s)
        if r.returncode != 0:
            return None, False, f"err:{r.stderr.strip()[:120]}"
        obj = json.loads(out_json.read_text())
        if not obj["ok"]:
            return None, False, "empty_forecast"
        return float(obj["avg"]), False, ""
    except subprocess.TimeoutExpired:
        return None, True, "foretell_timeout"
    finally:
        for p in (state_path, out_json):
            if p.exists():
                p.unlink()


def run_part_a3(suite_a: list) -> None:
    out_path = HOME / "part_a3_quiet.csv"
    done = _done_set(out_path)
    cols = ["tree", "family", "rotations", "quiet", "found_avg", "pred_law", "pred_rival",
            "rel_miss_law", "rel_miss_rival", "wall_s", "censored", "note"]
    for g, _, s, rot, meta in suite_a:
        if rot < 1 or len(g.nodes) > 6000 or g.name in done:
            continue
        tpath = G7.TREE_DIR / f"{g.name}.tree"
        if not tpath.exists():
            g.save(str(tpath))
        D, wall, cens = run_t03(g, 100_000, [1000], [1000, 75_000, 100_000], tag=g.name, timeout=300)
        row = {c: np.nan for c in cols}
        row.update({"tree": g.name, "family": meta["family"], "rotations": rot, "quiet": False,
                    "wall_s": wall, "censored": bool(cens), "note": ""})
        if cens or D is None:
            row["note"] = "t03_timeout"
            _append_rows(out_path, [row])
            continue
        win = D["win"]
        mean_ln_avg = float(win[-1, 4])
        last_change = int(win[-1, 8])
        quiet = (last_change <= 1000)
        row["quiet"] = bool(quiet)
        found = float(np.exp(mean_ln_avg))
        last_err_1000 = float(np.exp(win[0, 2]))
        pred_rival = last_err_1000 / 86_603.0
        row["found_avg"] = found
        row["pred_rival"] = pred_rival
        row["rel_miss_rival"] = abs(found - pred_rival) / max(found, 1e-300)
        st_path = HOME / f"a3_st_{g.name}.npz"
        oj_path = HOME / f"a3_oj_{g.name}.json"
        np.savez(st_path, R0=D["R"][0][0:1], R1=D["R"][1][0:1], G0=D["G"][0][0:1], G1=D["G"][1][0:1])
        t_f0 = time.perf_counter()
        pred_ln_avg, f_cens, note = _foretell_with_timeout(tpath, st_path, oj_path, timeout_s=60.0)
        row["wall_s"] = wall + (time.perf_counter() - t_f0)
        row["censored"] = bool(f_cens)
        row["note"] = note
        if pred_ln_avg is not None:
            pred_law = float(np.exp(pred_ln_avg))
            row["pred_law"] = pred_law
            row["rel_miss_law"] = abs(found - pred_law) / max(found, 1e-300)
        _append_rows(out_path, [row])


def run_part_b1(n_per_family: int = 12) -> None:
    out_path = HOME / "part_b1.csv"
    done = _done_set(out_path)
    suite = G7.build_suite_part_b(n_per_family=n_per_family, base_seed=G7.TEST_B_BASE)
    for idx, (g, meta) in enumerate(suite):
        if g.name in done:
            continue
        s = G.solve(g, inner=True)
        ws = verified_ways(g, s.sigma, lot=G7.TEST_B_BASE + idx * 31)
        rows = []
        for wname, (new, sig_new) in ws.items():
            # Save rewritten tree for lab run
            wt = G7.TREE_DIR / f"{g.name}__{wname.replace(' ', '_')}.tree"
            new.save(str(wt))
            seeds = (G7.TEST_B1_SEEDS + G7.TEST_B1_EXTRA_SEEDS) if wname == "as it is" else G7.TEST_B1_SEEDS
            df, wall, cens = run_lab_sampled(wt, "cfr", "es", "1", 3_000_000, seeds, first=3_000_000, points=1, timeout=180)
            if cens or df is None or df.empty:
                rows.append({"tree": g.name, "family": meta["family"], "way": wname, "censored": True, "wall_s": wall})
                continue
            found_err = float(np.exp(np.log(df["nash_conv"].clip(lower=1e-30)).mean()))
            mean_T = float(df["steps"].mean() / 2.0)
            t2 = R7.t2_three_clause(new, sig_new, mean_T, draws=32, rng=np.random.default_rng(G7.TEST_B1_SEEDS[0] + idx))
            wiki_exact, roots_mean = R7.wiki_noise_sum(new, sig_new)
            avg100 = G.run(new, G.RULES["cfr"], 100).average()
            wiki_cfr100, _ = R7.wiki_noise_sum(new, avg100)
            rows.append({
                "tree": g.name, "family": meta["family"], "way": wname, "nodes": len(new.nodes),
                "T_mean": mean_T, "found_err": found_err,
                "pred_t2": t2["told"], "pred_price_alone": t2["price"],
                "pred_wiki_exact": wiki_exact / np.sqrt(max(mean_T, 1.0)),
                "pred_wiki_cfr100": wiki_cfr100 / np.sqrt(max(mean_T, 1.0)),
                "pred_roots_mean": roots_mean / np.sqrt(max(mean_T, 1.0)),
                "wall_s": wall, "censored": False,
            })
        _append_rows(out_path, rows)


def run_part_b2(n_per_family: int = 12) -> None:
    out_path = HOME / "part_b2.csv"
    done = _done_set(out_path)
    suite = G7.build_suite_part_b(n_per_family=n_per_family, base_seed=G7.TEST_B_BASE)
    for g, meta in suite:
        if g.name in done:
            continue
        tpath = G7.TREE_DIR / f"{g.name}.tree"
        if not tpath.exists():
            g.save(str(tpath))
        s = G.solve(g, inner=True)
        kappa = float(W.floor_price(g, s.sigma).sum())
        rows = []
        for arm, algo in (("fading", "dcfr:2:0.5:1"), ("floored", "dcfr:2:0.5:1+")):
            df, wall, cens = run_lab_sampled(
                tpath, algo, "es+even:opp/predict", "1000/hold:10", 30_000_000,
                G7.TEST_B2_SEEDS, first=1_000_000, points=1, timeout=300,
            )
            if cens or df is None or df.empty:
                rows.append({"tree": g.name, "family": meta["family"], "arm": arm, "censored": True, "wall_s": wall})
                continue
            for _, r in df.iterrows():
                b_snap = int(min((1_000_000, 10_000_000, 30_000_000), key=lambda x: abs(np.log(max(r["touches"], 1) / x))))
                rows.append({
                    "tree": g.name, "family": meta["family"], "arm": arm, "seed": int(r["seed"]),
                    "nodes": b_snap, "actual_touches": int(r["touches"]),
                    "error": float(r["nash_conv"]), "wall_s": wall, "censored": False, "kappa": kappa,
                })
        # Classify stratum based on fading run slope 1M -> 30M
        rdf = pd.DataFrame(rows)
        fade = rdf[(rdf["arm"] == "fading") & (~rdf["censored"])]
        e1 = np.log(fade[fade["nodes"] == 1_000_000]["error"].clip(lower=1e-30)).mean()
        e30 = np.log(fade[fade["nodes"] == 30_000_000]["error"].clip(lower=1e-30)).mean()
        slope = (e30 - e1) / np.log(30.0) if (np.isfinite(e1) and np.isfinite(e30)) else np.nan
        if slope < -1.5 and kappa > 0:
            stratum = "settled_kappa_pos"
        elif slope >= -1.5:
            stratum = "stayed_mixing"
        else:
            stratum = "settled_kappa_zero"
        for row in rows:
            row["stratum"] = stratum
        _append_rows(out_path, rows)


def run_part_c(suite_a: list) -> None:
    out_path = HOME / "part_c.csv"
    done = _done_set(out_path)
    for g, h_plans, s, rot, meta in suite_a:
        if s.free == [0, 0] or g.name in done:
            continue
        # Non-synthetic opponents (frozen before runs)
        es_runs, w_es, c_es = run_sampler("es", g, 2000, G7.TEST_C_ES_SEEDS, tag=f"{g.name}_es", timeout=120)
        os_runs, w_os, c_os = run_sampler("os:0.6", g, 5000, G7.TEST_C_OS_SEEDS, tag=f"{g.name}_os", timeout=120)
        pdcfr5 = G.run(g, G.RULES["pdcfr+"], 5).average()
        pdcfr5_plans = g.plans(pdcfr5)
        opps: dict[str, list[np.ndarray]] = {
            "heuristic": h_plans,
            "pdcfr_early_5": pdcfr5_plans,
        }
        if not c_es and es_runs:
            opps["es_early_2k"] = [np.mean([r[p] for r in es_runs], axis=0) for p in (0, 1)]
        if not c_os and os_runs:
            opps["os_early_5k"] = [np.mean([r[p] for r in os_runs], axis=0) for p in (0, 1)]

        err_obj = T5.Erring(g, s, opps)
        keep_opps = [k for k, v in err_obj.can.items() if np.isfinite(v) and v >= 0.01 * g.range]
        if not keep_opps:
            continue

        # Primary arms via T05/run.exe
        jobs = [
            (0, PLUS_RULE, 0.0, 0, 0, [500, 1000, 1500, 3000]),
            (0, PLUS_RULE, T5.SHARE, 1000 // T5.PART, 0, [500, 1000]),
            (0, HALF_RULE, 0.0, 0, 0, [5000, 10_000]),
        ]
        res, _, cens = run_t05([g], jobs, tag=g.name, timeout=180)
        if cens or res is None:
            _append_rows(out_path, [{"tree": g.name, "censored": True}])
            continue
        arms = {
            "CFR+ 1000": T5.average(g, res[0][1000], res[0][500]),
            "CFR+ 3000": T5.average(g, res[0][3000], res[0][1500]),
            "CFR+ 1000 partner": T5.average(g, res[1][1000], res[1][500]),
            "half 10000": T5.last(g, HALF_RULE, res[2][10_000], 10_000),
        }
        # Second solves via T5.over()
        s_games, s_jobs, s_who = [], [], []
        for label, base_arm, rule, passes in (
            ("CFR+ 1000 again", "CFR+ 1000", PLUS_RULE, 1000),
            ("CFR+ 1000 partner->again", "CFR+ 1000 partner", PLUS_RULE, 1000),
            ("half 10000 again", "half 10000", HALF_RULE, 10_000),
        ):
            for p in (0, 1):
                if s.free[p]:
                    s_games.append(T5.over(g, p, arms[base_arm][p]))
                    s_jobs.append((len(s_games) - 1, rule, T5.SHARE, passes // T5.PART, 0, [passes // 2, passes]))
                    s_who.append((label, p, rule, passes))
        s_res, _, s_cens = run_t05(s_games, s_jobs, tag=f"{g.name}_ag", timeout=240)
        if s_cens or s_res is None:
            _append_rows(out_path, [{"tree": g.name, "censored": True}])
            continue
        for label, base_arm in (
            ("CFR+ 1000 again", "CFR+ 1000"),
            ("CFR+ 1000 partner->again", "CFR+ 1000 partner"),
            ("half 10000 again", "half 10000"),
        ):
            arms[label] = [arms[base_arm][0].copy(), arms[base_arm][1].copy()]
        for (label, p, rule, passes), state in zip(s_who, s_res):
            arms[label][p] = (T5.last(g, rule, state[passes], passes) if rule is HALF_RULE else T5.average(g, state[passes], state[passes // 2]))[p]

        rows = []
        for arm_name, x in arms.items():
            e_avg = float(g.nash_conv(x))
            wins = err_obj.win(x)
            for opp in keep_opps:
                cbw = float(err_obj.can[opp])
                rows.append({
                    "tree": g.name, "family": meta["family"], "opponent": opp, "arm": arm_name,
                    "won": float(wins[opp] * cbw), "can_be_won": cbw, "range": float(g.range),
                    "err_avg": e_avg, "censored": False,
                })
        _append_rows(out_path, rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-phase-b", action="store_true", help="Required to touch test seeds 940,000-941,799")
    ap.add_argument("part", choices=["A1", "A2", "A3", "B1", "B2", "C", "all"])
    args = ap.parse_args()
    if not args.confirm_phase_b:
        sys.exit("Refusing to run test seeds (940,000-941,799) without --confirm-phase-b. Stop after Phase A.")
    suite_a = G7.build_suite_part_a_small() if args.part in ("A1", "A3", "C", "all") else []
    if args.part in ("A1", "all"):
        run_part_a1(suite_a)
    if args.part in ("A2", "all"):
        run_part_a2()
    if args.part in ("A3", "all"):
        run_part_a3(suite_a)
    if args.part in ("B1", "all"):
        run_part_b1()
    if args.part in ("B2", "all"):
        run_part_b2()
    if args.part in ("C", "all"):
        run_part_c(suite_a)


if __name__ == "__main__":
    main()
