"""Topic 28: the learned e2v2 policies and the reference equilibria over the endgames' trees

    python experiments/t28_data.py build        the four trees (exported by topic 08) as sequence forms, F:/.../t28/seq
    python experiments/t28_data.py sigmas       every strategy file laid over its tree's action slots, F:/.../t28/sigma
    python experiments/t28_data.py pokesim      the checks that need a pokesim process, one at a time: f08_export's own
                                                reading of one learned file, and --reveal at the three learned e10 files

Everything after `build` and `sigmas` runs offline on those files. A strategy file (pokesim's
crates/mccfr/src/table.rs `save_strategy`) is a 32-byte header and one record per infoset: player, key and ten 32-bit
probabilities indexed by choice (moves 0-3, switches 4-9). The tree file holds the same keys, and an infoset's actions
are its legal choices in index order (`ChoiceSet::iter`), so a row is read as f08_export reads it once the legal
choices are known. They are taken from the three learned files (a softmax policy gives every legal choice a positive
probability), and `sigmas` asserts that this gives exactly the tree's number of actions at every infoset, and that the
solved files read this way equal f08_export's output (topic 08's and topic 12's .sigma files) to rounding (the row's
normalisation, under 1e-15). So no pokesim process is needed for the strategies.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import swap_test as ST  # noqa: E402

ROOT = HERE.parent
RESULTS = ROOT / "results"
DATA = Path(os.environ.get("T28_DATA", r"F:\claude-hdd-scratch\rust_mc_cfr-lab\t28"))
TREES = Path(r"F:\claude-hdd-scratch\rust_mc_cfr-lab\f08")
F12 = Path(r"F:\claude-hdd-scratch\rust_mc_cfr-lab\f12")
POKE = Path(r"D:\claud-ssd-scratch\pokesim-strategy")
GAMES = ["e7", "e8", "e9", "e10"]
POLICIES = {"s205": "e2v2-alpha0.4-s205", "s206": "e2v2-alpha0.4-s206", "annealed": "e2v2-an-x25-p3"}
# the solved strategies, by label; topic 12's follow-up lists their rules (R and R25 are pokesim's own study)
REFS = {"t12": GAMES, "R": ["e8", "e10"], "R25": ["e8", "e10"], "w6000": ["e8", "e10"], "plain": ["e8", "e10"], "ucf": ["e8"],
        "e16": ["e10"], "mean": ["e10"]}
ACTIONS = 10


def path_of(game, label):
    if label in POLICIES:
        return POKE / "learned" / f"{POLICIES[label]}-{game}.strategy"
    if label == "t12":
        return POKE / "t12" / f"{game}.strategy"
    if label in ("R", "R25"):
        return POKE / "fullwidth" / "runs" / f"{game}-{label}.strategy"
    return F12 / "strategies" / f"{game}-{label}.strategy"


def seq(game):
    return ST.SeqForm.load(DATA / "seq" / f"{game}.npz")


def sigma(game, label):
    return np.load(DATA / "sigma" / f"{game}-{label}.npy")


def write(frame, name, digits="%.9g"):
    """results/NAME.csv and its committed copy, NAME.csv.gz"""
    import gzip
    text = frame.to_csv(index=False, float_format=digits, lineterminator="\n")
    (RESULTS / f"{name}.csv").write_text(text, encoding="utf-8", newline="\n")
    with open(RESULTS / f"{name}.csv.gz", "wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
        z.write(text.encode())


def rows(path, S):
    """The file's row of every infoset of the tree (nan rows where the file lacks it), and how many it lacks"""
    raw = np.fromfile(path, dtype=np.uint8)
    assert bytes(raw[:8]) == b"PKSSTRAT"
    assert np.frombuffer(raw[8:16].tobytes(), dtype="<u4").tolist() == [1, ACTIONS]
    n = int(np.frombuffer(raw[16:24].tobytes(), dtype="<u8")[0])
    rec = np.frombuffer(raw, dtype=np.dtype([("player", "u1"), ("pad", "V7"), ("key", "<u8"), ("p", "<f4", (ACTIONS,))]), offset=32)
    assert len(rec) == n
    order = np.lexsort((rec["key"], rec["player"]))
    fp, fk = rec["player"][order], rec["key"][order]
    split = np.searchsorted(fp, 1)
    at = np.where(S.player == 0, np.searchsorted(fk[:split], S.key), split + np.searchsorted(fk[split:], S.key))
    at = np.minimum(at, n - 1)
    have = (fk[at] == S.key) & (fp[at] == S.player)
    out = rec["p"][order[at]].astype(np.float64)
    out[~have] = np.nan
    return out, int((~have).sum())


def build():
    (DATA / "seq").mkdir(parents=True, exist_ok=True)
    for g in GAMES:
        t0 = time.time()
        S = ST.SeqForm.from_tree(TREES / f"{g}.tree")
        S.save(DATA / "seq" / f"{g}.npz")
        n, t = S.arrays["sizes"]
        print(f"{g}: {n} nodes, {t} terminals -> {len(S.arrays['pay'])} sequence pairs, {S.NI} infosets, {S.real.sum()} with a choice, "
              f"{S.ns} action slots, own decisions at most {S.depth.max() + 1}, payoffs {S.arrays['payoff_range']} ({time.time() - t0:.0f}s)", flush=True)


def sigmas():
    (DATA / "sigma").mkdir(parents=True, exist_ok=True)
    for g in GAMES:
        S = seq(g)
        learned = {k: rows(path_of(g, k), S) for k in POLICIES}
        legal = np.zeros((S.NI, ACTIONS), dtype=bool)
        for r, _ in learned.values():
            legal |= r > 0
        agree = legal.sum(axis=1) == S.nact
        print(f"{g}: legal choices read off the learned files; {(~agree).sum()} infosets disagree with the tree's number of actions", flush=True)
        assert agree.all()
        np.save(DATA / "sigma" / f"{g}-legal.npy", np.nonzero(legal)[1].astype(np.int8))  # the choice index of every slot
        for label in list(POLICIES) + [k for k, games in REFS.items() if g in games]:
            r, missing = learned[label] if label in learned else rows(path_of(g, label), S)
            illegal = np.nansum(np.where(legal, 0.0, r))
            x = np.nan_to_num(r[legal], nan=0.0)
            tot = np.add.reduceat(x, S.off[:-1])
            s = S.normalise(x)
            np.save(DATA / "sigma" / f"{g}-{label}.npy", s)
            line = f"  {label}: {missing} infosets missing from the file, {(tot <= 0).sum()} all-zero rows, {(np.abs(tot - 1) > 1e-5).sum()} sums off 1 by > 1e-5, " \
                   f"probability on illegal choices {illegal:.1e}, NashConv {S.nash_conv(s):.6e}, value {S.value(s):+.6f}"
            other = TREES / f"{g}.sigma" if label == "t12" else F12 / "export" / f"{g}-{label}.sigma"
            if other.exists():
                line += f"; largest difference from f08_export's {other.name}: {np.abs(np.fromfile(other, dtype='<f8') - s).max():.1e}"
            print(line, flush=True)


def free_gb():
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"], capture_output=True, text=True)
    return float(out.stdout) / 1024 ** 2


def run_watched(args, log):
    """One pokesim process at below-normal priority; stopped if the machine falls under 4 GB free"""
    for _ in range(60):
        if free_gb() >= 11:
            break
        time.sleep(10)
    else:
        raise SystemExit("under 11 GB free for ten minutes: not started")
    t0, low = time.time(), 1e9
    with open(log, "w", encoding="utf-8") as f:
        f.write("args: " + " ".join(str(a) for a in args[1:]) + "\n")
        f.flush()
        p = subprocess.Popen([str(a) for a in args], stdout=f, stderr=subprocess.STDOUT, creationflags=0x4000)
        while p.poll() is None:
            low = min(low, free_gb())
            if low < 4:
                p.kill()
                raise SystemExit(f"stopped: {low:.1f} GB free")
            time.sleep(1.5)
    print(f"  {Path(log).name}: {time.time() - t0:.0f}s, least free memory {low:.1f} GB, exit {p.returncode}", flush=True)


def pokesim(labels=POLICIES):
    logs = RESULTS / "t28-pokesim"
    logs.mkdir(exist_ok=True)
    (DATA / "reveal").mkdir(parents=True, exist_ok=True)
    (DATA / "check").mkdir(parents=True, exist_ok=True)
    log = logs / "e10-annealed-export.txt"
    if not log.exists():
        run_watched([F12 / "bin" / "f08_export.exe", "e10", DATA / "check" / "e10.tree", "--threads", "2", "--strategy", path_of("e10", "annealed"),
                     DATA / "check" / "e10-annealed.sigma"], log)
    print("f08_export on e10 annealed:", log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1])
    a = np.fromfile(DATA / "check" / "e10-annealed.sigma", dtype="<f8")
    print(f"  its sigma against this reader's: largest difference {np.abs(a - sigma('e10', 'annealed')).max():.1e}; its tree",
          "identical to" if (DATA / "check" / "e10.tree").read_bytes() == (TREES / "e10.tree").read_bytes() else "DIFFERENT from", "topic 08's", flush=True)
    for label in labels:
        log = logs / f"e10-{label}-reveal.txt"
        if not log.exists():
            run_watched([F12 / "bin" / "pokesim-mccfr.exe", "e10", "--full-width", "--iterations", "0", "--threads", "2", "--load-strategy", path_of("e10", label),
                         "--reveal", DATA / "reveal" / f"e10-{label}-reveal.csv"], log)
        text = log.read_text(encoding="utf-8", errors="replace").splitlines()
        print("\n".join("  " + ln for ln in text if "loaded strategy: NashConv" in ln or "peak memory" in ln or " P1 team at 0" in ln or "plain best response" in ln), flush=True)


if __name__ == "__main__":
    ST.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what not in ("build", "sigmas", "pokesim"):
        raise SystemExit(__doc__)
    if what == "pokesim":
        pokesim(sys.argv[2:] or POLICIES)
    else:
        {"build": build, "sigmas": sigmas}[what]()
