"""Batch 12's follow-up F20, "What do the same games hold?": the table's runs, 6 thin pokers x 4 sampled ways x 4 seeds, two readings each.

Plan: research_topics_12/follow-ups.md in claude-scratch, F20 and amendment 1. One path a game is read at 2 and 4 million traversals; every move tried is read at the nodes that one path had there
(mean over its seeds). The program's own rows go to HOME/raw, unchanged, the command lines to calls.txt, core-seconds to cpu.jsonl. No error is printed or read here: checks compare them by equality only.
Idle priority, logical processor 20, one call at a time under lock20; leaves if HOME/STOP is there, stops at 400 core-seconds.

    b12_f20_run.py          the 24 calls, then the checks (HOME must be new or empty)
    b12_f20_run.py more     goes on after a break: files that are there stay
"""
import csv, ctypes, json, msvcrt, os, subprocess, sys, time
from pathlib import Path

DATA = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab")
HOME, LOCK, LAB = DATA / "b12-f20", DATA / "lock20", DATA / "t35/bin/lab-2982ba6+t35.exe"
OWN = Path("C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/b12-f20")      # the checks' second runs
BETS, READ, MOST, IDLE = ["1-1", "1-2", "2-4", "1-4", "3-3", "2-2"], (2_000_000, 4_000_000), 400, 0x40
ARMS = {"one-plain": "os:0.6/predict", "one-even": "os:0.6+even:all/predict", "every-plain": "es/predict", "every-even": "es+even:opp/predict"}
TWIN = {"every-plain": "one-plain", "every-even": "one-even"}                              # whose nodes set the targets
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
longest, noted = 0.0, 0.0


def settle():
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    k32.SetPriorityClass.argtypes, k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_uint32], [ctypes.c_void_p, ctypes.c_size_t]
    me = k32.GetCurrentProcess()
    assert k32.SetPriorityClass(me, IDLE) and k32.SetProcessAffinityMask(me, 1 << 20)


def spent():
    f = HOME / "cpu.jsonl"
    return sum(json.loads(x)["cpu"] for x in f.read_text().splitlines()) if f.exists() else 0.0


def note(what, more=0.0):
    global noted
    now = time.process_time()
    with open(HOME / "cpu.jsonl", "a") as f:
        f.write(json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), what=what, cpu=round(now - noted + more, 3))) + "\n")
    noted = now


def leave():
    if (HOME / "STOP").exists():
        sys.exit("STOP is there; what is finished stays")
    if spent() + longest > MOST:
        sys.exit(f"STOP: {spent():.0f} core-seconds used, the next call could cross {MOST}")


def call(path, bets, arm, unit, targets, what):
    """One call of the program under the lock; its output goes to `path` in one step"""
    global longest
    args = [str(LAB), "run", "--games", f"leduc:ranks=20:suits=1:rounds=2:cap=1:independent=1:ante=1:bets={bets}", "--algos", "dcfr:2:0.5:1", "--est", ARMS[arm], "--batch", "1000/hold:10",
            "--seeds", "1-4", unit, str(targets[-1]), "--first", str(targets[-1]), "--points", "1", *(["--at", str(targets[0])] if targets[1:] else []), "--jobs", "1", "--nc", "precise"]
    with open(LOCK, "a+b") as f:
        while True:
            leave()
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(1)
        try:
            p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=IDLE)
            out, err = p.communicate()
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    t = [ctypes.c_ulonglong() for _ in range(4)]
    k32.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
    assert k32.GetProcessTimes(int(p._handle), *map(ctypes.byref, t))
    cpu = (t[2].value + t[3].value) / 1e7
    longest = max(longest, cpu)
    note(what, cpu)
    with open(HOME / "calls.txt", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"# {what}\n{subprocess.list2cmdline(args)}\n")
    if p.returncode:
        sys.exit(f"{what}: exit {p.returncode}, {err.decode(errors='replace')[-800:]}")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(out)
    os.replace(tmp, path)
    print(f"{time.strftime('%H:%M:%S')} {what}: {cpu:.1f} core-seconds, {spent():.0f} in all", flush=True)
    time.sleep(1.2)                                                         # so that another one waiting for the lock gets a turn


def rows(path):
    return list(csv.DictReader(x for x in path.read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")))


def nodes(path):
    """[(seed, steps, nodes)], by seed and nodes; the other columns are dropped here"""
    return sorted((int(r["seed"]), int(r["steps"]), int(r["touches"])) for r in rows(path))


def raw(bets, arm):
    return HOME / "raw" / f"{bets.replace('-', '_')}-{arm}.csv"


def targets(bets, arm):
    if arm not in TWIN:
        return READ
    n = nodes(raw(bets, TWIN[arm]))
    return tuple(int(sum(t for _, s, t in n if s == at) / 4 + 0.5) for at in READ)


def runs():
    for b in BETS:
        for a in ARMS:
            if not raw(b, a).exists():
                call(raw(b, a), b, a, "--touches" if a in TWIN else "--steps", targets(b, a), f"{b} {a}")


def checks():
    good = True
    def say(what, ok):
        nonlocal good
        good &= ok
        print(f"{'ok ' if ok else 'BAD'} {what}", flush=True)
    files = sorted((HOME / "raw").iterdir())
    say(f"(c) {len(files)} files, the 24 expected", files == sorted(raw(b, a) for b in BETS for a in ARMS))
    for a in ARMS:
        per, past = [], []
        for b in BETS:
            n, want = nodes(raw(b, a)), targets(b, a)
            say(f"(c) {b} {a}: seeds 1 to 4, two readings each", [s for s, _, _ in n] == [1, 1, 2, 2, 3, 3, 4, 4])
            if a in TWIN:
                over = [t - want[i % 2] for i, (_, _, t) in enumerate(n)]
                say(f"    nodes at or past their targets {want}: by {min(over)} to {max(over)}", min(over) >= 0 and all(n[i][2] < want[1] for i in range(0, 8, 2)))
                past += [o / want[i % 2] for i, o in enumerate(over)]
            else:
                say("    steps exactly 2 and 4 million", [s for _, s, _ in n] == [*READ] * 4)
            say("(d) the four seeds differ in traversals or nodes, at both readings", all(len({n[i][1:] for i in range(j, 8, 2)}) == 4 for j in (0, 1)))    # nodes alone can tie where they are the budget
            per += [t / s for _, s, t in n]
        print(f"    {a}: nodes a traversal {min(per):.4f} to {max(per):.4f}, mean {sum(per) / len(per):.4f}" + (f"; past the target by at most {max(past):.2e} of it" if past else ""), flush=True)
    a2, b2 = OWN / "again-1_4-every-even.csv", OWN / "ends-at-2m-1_4-one-plain.csv"
    call(a2, "1-4", "every-even", "--touches", targets("1-4", "every-even"), "check a: 1-4 every-even again")
    bare = lambda p: [{k: v for k, v in r.items() if k not in ("run_id", "seconds")} for r in rows(p)]
    say("(a) 1-4 every-even again: the same rows but for run_id and seconds", bare(a2) == bare(raw("1-4", "every-even")))
    call(b2, "1-4", "one-plain", "--steps", READ[:1], "check b: 1-4 one-plain, ends at 2 million")
    say("(b) 1-4 one-plain at 2 million: the same as in a run that ends there", len(bare(b2)) == 4 and bare(b2) == [r for r in bare(raw("1-4", "one-plain")) if r["steps"] == str(READ[0])])
    print("all checks ok" if good else "SOME CHECKS ARE BAD", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["more"] and HOME.exists() and any(HOME.iterdir()):
        sys.exit(f"STOP: {HOME} has files in it")
    settle()
    (HOME / "raw").mkdir(parents=True, exist_ok=True)
    OWN.mkdir(parents=True, exist_ok=True)
    runs()
    checks()
    note("checks")
    print(f"{spent():.1f} core-seconds in all", flush=True)
