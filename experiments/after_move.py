"""Does the lab still work, with the same numbers? Written 28 December 2026, before its folder moved.    (C:/Users/Sam/.venvs/cfr-lab/Scripts/python.exe experiments/after_move.py)
    after_move.py            all of it; ends with "ALL THE SAME" or names what differs
    after_move.py first      keeps this machine's answers as the expected ones, in results/after-move.json (done once, before the move)
1. builds the lab afresh in a folder of its own on F: and runs three small calls with fixed seeds (exact, sampled, half prediction): every column but the times
2. reads topics 105 and 108 again from the counts kept on F: (their printed text)
3. b16_check.py: the attack library against the draft's scripts in the topic folder of batch 16
4. git: the branch, a clean `git fsck`, and the main checkout as this one's worktree
Reads no path from outside but F: and the topic folder; nothing is trained."""
import csv, hashlib, io, json, os, re, subprocess, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).parent; ROOT = HERE.parent; KEEP = ROOT / "results/after-move.json"; TARGET = "F:/claude-hdd-scratch/rust_mc_cfr-lab/after-move/target"
ENV = dict(os.environ, CARGO_TARGET_DIR=TARGET, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")
CALLS = {"exact": "run --games leduc --algos pdcfr+ --est full --steps 200 --seeds 1", "half prediction": "run --games leduc --algos pdcfr+/guess:cur:1:0.5 --est full --steps 200 --seeds 1", "sampled": "run --games leduc --algos dcfr:2:0.5:1 --est es+even:opp/predict --batch 1000/hold:10 --touches 1000000 --seeds 1"}


def run(cmd, cwd=ROOT):
    p = subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True, encoding="utf-8"); return p.returncode, p.stdout, p.stderr


def table(text):
    """A csv without its comments and its columns of time and speed"""
    rows = list(csv.DictReader(io.StringIO("\n".join(l for l in text.splitlines() if l and not l.startswith("#"))))); return [{k: v for k, v in r.items() if not re.search("sec|time|speed|per_s|wall|cpu", k or "")} for r in rows]


def everything():
    out, took = {}, {}
    def note(what, t, value): out[what], took[what] = value, round(time.time() - t, 1); print(f"  {what}: {took[what]} s", flush=True)
    t = time.time(); code, _, err = run(["cargo", "build", "--release", "--offline", "-j", "2", "--bin", "lab"]); assert code == 0, err[-2000:]; note("build", t, "built")
    for what, call in CALLS.items(): t = time.time(); code, text, err = run([TARGET + "/release/lab.exe", *call.split()]); assert code == 0, (call, err[-1500:]); rows = table(text); assert rows, (call, text[:500], err[:500]); note(what, t, dict(call=call, rows=len(rows), last=rows[-1], sha=hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]))
    for what in ("t105_recount", "t108_recount", "b16_check"): t = time.time(); code, text, err = run([sys.executable, what + ".py"], HERE); assert code == 0, (what, err[-1500:]); note(what, t, dict(lines=len(text.splitlines()), sha=hashlib.sha256(text.replace("\r", "").encode()).hexdigest()[:16]))
    t = time.time(); code, text, err = run(["git", "fsck", "--connectivity-only"]); note("git", t, dict(fsck=code, branch=run(["git", "branch", "--show-current"])[1].strip(), worktrees=len(run(["git", "worktree", "list"])[1].splitlines()))); return out


if __name__ == "__main__":
    out = everything()
    if sys.argv[1:] == ["first"]: KEEP.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n"); print("kept", KEEP); sys.exit()
    old = json.loads(KEEP.read_text(encoding="utf-8")); bad = [k for k in old if out.get(k) != old[k]]
    for k in bad: print("DIFFERS", k, "\n  before", old[k], "\n  now   ", out.get(k))
    print("ALL THE SAME" if not bad else f"{len(bad)} differ"); sys.exit(bool(bad))
