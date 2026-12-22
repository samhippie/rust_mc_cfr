"""Topic 11 follow-up 4: does the swapped pace (P3's /pacepun) make the opponent's best response
jump?

    python experiments/f11_mech.py games      the games and the signal file
    python experiments/f11_mech.py repro      the swapped rule's recorded runs reproduce?
    python experiments/f11_mech.py bisect     which commit changed them (needs two older builds)
    python experiments/f11_mech.py p3now      the swapped rule on half B with this binary
    python experiments/f11_mech.py select     keep the games still 2x worse with this binary
    python experiments/f11_mech.py units      lab cycle's iterations against lab run's budget
    python experiments/f11_mech.py check      the Python best response against `lab run`'s NashConv
    python experiments/f11_mech.py validity   the measure along UCF's own run, and kicks
    python experiments/f11_mech.py windows    the main windows at 5,000 (UCF, swapped, no pace)
    python experiments/f11_mech.py matched    UCF's window where its NashConv matches the swapped rule's
    python experiments/f11_mech.py pacecount  how often each rule's pace shrank and lifted

Everything here was fixed before the main windows ran; the validity part runs first.

Games: the half-B games where P3's deciding rule (free exact+cheap C=8.85: exact punishability
on LP games, cheap elsewhere) was 2x or more worse than UCF in the recorded single runs
(results/t11-ucf.csv against t11-halfb-free-8.85.csv, post-fix; 22 games), kept where the
swapped rule as this binary runs it is still 2x or more worse than that UCF run (part p3now:
af0b492, after the recorded runs, floors the pace's product of factors at 1e-200, and the
swapped rule's runs with all-free infosets changed; 17 of the 22 stay 2x worse, the other five
now tie or nearly). Fixed after p3now and before any window. Rules:
  UCF      pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse
  SWAPPED  UCF with /pacepun:8.85 (its signal from results/f11-mech-signals.tsv: the predeclared
           "free" exact values on LP games, the cheap ones elsewhere, as P3's deciding rule read)
  NOPACE   UCF without the pace (pdcfr+/gainp:10:0.6 with the same restarts): what the run does
           with neither signal, a control for distance from equilibrium at equal iterations
Copies: two, the game and the game scaled by 1.0000000001 (a rounding copy `lab cycle` can take).

Window: `lab cycle --steps T --window 100 --jobs 1 --nc plain` records, after each of the 100
passes after T, every action's played probability (the strategy of the pass). From those the
measure is computed in Python on the sequence form of `lab export`'s tree:
  For each pass t and each player p, p's best response to the other player's played strategy:
  bottom up, the counterfactual value of each of p's sequences against the opponent's plan,
  each infoset choosing its best action. Sticky with a tolerance delta: an infoset keeps its
  previous pass's choice while that action is within delta of the best (delta = 1e-9 x range in
  counterfactual value, the primary measure; delta = 0, exact ties only, beside it).
  churn(t) = sum over p of the L1 distance between the best responses' realisation plans at t
  and t - 1, over the sequences of p's infosets whose counterfactual reach (chance times the
  opponent's plan) is at least 1e-6 at both passes (the topic's amendment: lower reach is
  noise). The window's churn rate is 100 x the mean of churn(t) over its 99 consecutive pairs:
  the L1 change per 100 iterations. Also recorded: the share of (infoset, pass) pairs, at kept
  infosets the previous best response reaches, whose choice changed, and the played profile's
  NashConv over the range (mean over the window).

Readings of "at least 2x as often as UCF's" (topic 11's follow-up 4):
  same-iteration  each rule's window after T = 5,000 (lab cycle counts passes, not restart
                  checks, so this is a few iterations past `lab run`'s 5,000)
  matched         UCF's window after the first checkpoint of its own run (lab run, 50 a decade)
                  where its last iterate's NashConv is at or below the swapped rule's at 5,000 in
                  the same copy (lab cycle's printed value)
A same-iteration comparison favours finding the swapped rule churning more (it is further from
equilibrium); the matched one compares a late swapped window with an early UCF window, which
favours UCF churning more. Verdict: per copy, the geometric mean over games of swapped / UCF
churn rates (games where both are 0 count as 1; games where only UCF's is 0 are counted apart
and the mean is given without them as well). Confirmed if it is at least 2 in both readings and
both copies; refuted ("no difference", pointing to the cap rather than to instability) if the
same-iteration ratio is under 1.25 in both copies; otherwise inconclusive, with the reading
that differs named.

Validity check (part validity, before the main windows; topic 09's lesson):
  V1  UCF's windows after T = 30, 100, 300, 1000, 3000 and 5000 on six of the games: how the
      measure moves with the distance from equilibrium alone. If it rises steeply with NashConv,
      the same-iteration reading cannot tell the guess from its negation by itself.
  V2  kicks on three LP games: UCF at its matched-or-5,000 point, the regrets of one infoset
      multiplied by 0.01 once (`lab cycle --kick I:T:0.01`, a long step there), the flattest
      and the most punishable reached infosets by exact punishability (own reach at least 1e-3
      at the LP's equilibrium); the window after against the unkicked window. The measure can
      register a jump if a kick moves it clearly.
Amended after the validity part and before the main windows: V1 found the delta = 1e-9 measure
about flat in UCF's NashConv while the run is off the floor (within about +-25% from 1e-2 down to
1e-7 on each of the six games) and 0 once the run reaches the floor (delta = 0 stays high there:
exact near-ties keep flipping). So the same-iteration ratio is undefined or infinite wherever
UCF's window is at the floor and the swapped rule's is not, whatever the mechanism: on those
games it cannot tell the guess from its negation (untested there). The verdict therefore rests
on the matched reading (both windows off the floor by construction): confirmed if its geometric
mean of swapped / UCF churn is at least 2 in both copies; refuted ("no difference") if it is
under 1.25 in both copies; otherwise inconclusive. The same-iteration reading is reported on the
games where UCF's window churns (off the floor), with NOPACE beside it. V2's kicks raised the
measure on duel:seed=65 (from 0 to about 2,000 per 100 at T = 5,000, by about 25% at T = 300);
on the two other games the kicked infosets' scaling changed nothing in the window at all.
Per-window rows: results/f11-mech-windows.csv; per-pass rows on F:/claude-hdd-scratch/rust_mc_cfr-lab/f11/mech/.
"""

import ctypes
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
import e10  # noqa: E402
import equilibria  # noqa: E402
import prototype  # noqa: E402

LAB = str(ROOT / "target-alt2" / "release" / "lab.exe")
BIN = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f11/bin")
equilibria.LAB = LAB
_spec = importlib.util.spec_from_file_location("t03_driver", ROOT / "experiments" / "t03_neartie.py")
t03 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t03)

SCRATCH = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f11/mech")
TMP = Path(os.environ.get("F11_TMP", "C:/Users/Sam/AppData/Local/Temp/claude/s/442553463234/scratchpad/f11/mech"))
BELOW_NORMAL = 0x4000
T = "/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001" + T
SWAPPED = UCF.replace("/restart-avg", "/pacepun:8.85/restart-avg")
NOPACE = "pdcfr+/gainp:10:0.6" + T
RULES = {"ucf": UCF, "swapped": SWAPPED, "nopace": NOPACE}
SCALE = "1.0000000001"
SIGNALS = RESULTS / "f11-mech-signals.tsv"
WINDOW = 100
STEPS = 5000
REACH = 1e-6
# d9: 1e-9 x range (primary); d0: exact ties only; r1 (added after the first main windows, a
# robustness reading against near-tie flips): 0.1 x the played profile's NashConv at that pass
DELTAS = {"d9": 1e-9, "d0": 0.0, "r1": "rel:0.1"}
V1_GAMES = ["leduc:cap=1", "signal:seed=19", "signal:seed=63", "duel:seed=65", "signal:seed=34", "leduc:ranks=4"]
V1_T = [30, 100, 300, 1000, 3000, 5000]
V2_GAMES = ["leduc:cap=1", "signal:seed=34", "duel:seed=65"]


def lower_priority():
    if os.name == "nt":
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), BELOW_NORMAL):
            print("could not lower the priority", file=sys.stderr)


def cpu_load():
    cmd = "(Get-Counter '\\Processor(_Total)\\% Processor Time' -SampleInterval 2 -MaxSamples 3).CounterSamples | % { $_.CookedValue }"
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.split()
    return sum(float(v) for v in out) / max(len(out), 1)


def allowed(running):
    load = cpu_load()
    other = max(0.0, load - running * 100 / 32)
    n = max(1, min(int(os.environ.get("JOBS", "6")), int((70 - other) / 3.2)))
    print(f"  load {load:.0f}% (others {other:.0f}%): {n} processes", flush=True)
    return n


def safe(name):
    return re.sub(r"[^A-Za-z0-9.+-]", "_", name)


def lab(*args, out=None):
    r = subprocess.run([LAB, *map(str, args)], check=True, capture_output=True, text=True, cwd=ROOT, creationflags=BELOW_NORMAL)
    return r.stdout


# ---------------------------------------------------------------- games and signals


def source(name):
    p = RESULTS / name
    return p if p.exists() else Path(str(p) + ".gz")


def game_table():
    spec = importlib.util.spec_from_file_location("t11_pace_an", ROOT / "analysis" / "t11_pace.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    run = m.run
    _, b = run.halves()
    lp = run.lp_games()
    s = m.load(["t11-ucf", "t11-halfb-free-8.85"], run.STEPS)
    s["deciding"] = [s.loc[g, "free exact C=8.85"] if g in lp else s.loc[g, "free cheap C=8.85"] for g in s.index]
    x = s.loc[[g for g in b if g in s.index]]
    dl = x.deciding - x.UCF
    w = x[dl > np.log10(2)][["UCF", "deciding"]].copy()
    w["log_ratio"] = dl[dl > np.log10(2)]
    w["lp"] = [g in lp for g in w.index]
    c = pd.read_csv(RESULTS / "e4-corpus.csv").set_index("game")
    w["nodes"] = c.nodes.reindex(w.index)
    return w.sort_values("nodes")


def write_games():
    w = game_table()
    w.to_csv(RESULTS / "f11-mech-games.csv")
    ex = pd.read_csv(RESULTS / "t11-signals-exact.tsv", sep="\t")
    ch = pd.read_csv(RESULTS / "t11-signals-cheap.tsv", sep="\t")
    n = 0
    with open(SIGNALS, "w", encoding="utf-8", newline="\n") as f:
        f.write("game\tinfoset\tvalue\n")
        for g, r in w.iterrows():
            src = ex if r.lp else ch
            rows = src[src.game == g]
            assert len(rows), g
            for name in (g, f"{g}+scale:{SCALE}"):
                for q in rows.itertuples():
                    f.write(f"{name}\t{int(q.infoset)}\t{q.value!r}\n")
                    n += 1
    print(w.to_string())
    print(f"wrote {SIGNALS}: {n} lines for {len(w)} games")


def repro():
    """two games' recorded swapped runs (t11-halfb-free-8.85, plain scoring) against this binary"""
    rec = pd.read_csv(source("t11-halfb-free-8.85.csv"))
    rows = []
    for g, sig in (("leduc:cap=1", "t11-signals-exact"), ("signal:seed=19", "t11-signals-cheap")):
        r = rec[(rec.game == g) & (rec.signal == sig)]
        TMP.mkdir(parents=True, exist_ok=True)
        out = TMP / f"repro-{safe(g)}.csv"
        out.unlink(missing_ok=True)
        lab("run", "--jobs", "1", "--games", g, "--algos", SWAPPED, "--est", "full", "--steps", STEPS, "--points", "4", "--nc", "plain",
            "--pace-signal", RESULTS / f"{sig}.tsv", "--out", out)
        now = pd.read_csv(out)
        m = r.drop_duplicates("steps").merge(now.drop_duplicates("steps"), on="steps", suffixes=("_rec", "_now"))  # the first checkpoint repeats
        same = bool(((m.nash_conv_rec == m.nash_conv_now) & (m.nash_conv_last_rec == m.nash_conv_last_now)).all()) and len(m) == r.steps.nunique()
        rows.append({"game": g, "signal": sig, "checkpoints": len(m), "identical": same,
                     "nc_5000_rec": r[r.steps == r.steps.max()].nash_conv.iloc[0], "nc_5000_now": now[now.steps == now.steps.max()].nash_conv.iloc[0]})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f11-mech-repro.csv", index=False, float_format="%.17g")
    print(d.to_string())


def bisect():
    """which commit changed the swapped rule's runs: the two repro games on lab built from
    fd286a8 and af0b492 (pinned in F:/claude-hdd-scratch/rust_mc_cfr-lab/f11/bin/) and on this
    round's binary, against the recorded runs; results/f11-mech-bisect.csv"""
    rec = pd.read_csv(source("t11-halfb-free-8.85.csv"))
    bins = {"fd286a8": BIN / "lab-fd286a8.exe", "af0b492": BIN / "lab-af0b492.exe", "f11": Path(LAB)}
    rows = []
    TMP.mkdir(parents=True, exist_ok=True)
    for g, sig in (("leduc:cap=1", "t11-signals-exact"), ("signal:seed=19", "t11-signals-cheap")):
        r = rec[(rec.game == g) & (rec.signal == sig)]
        for name, exe in bins.items():
            out = TMP / f"bisect-{name}-{safe(g)}.csv"
            out.unlink(missing_ok=True)
            subprocess.run([str(exe), "run", "--jobs", "1", "--games", g, "--algos", SWAPPED, "--est", "full", "--steps", str(STEPS),
                            "--points", "4", *([] if name == "fd286a8" else ["--nc", "plain"]),  # no --nc before af0b492: plain
                            "--pace-signal", str(RESULTS / f"{sig}.tsv"), "--out", str(out)],
                           check=True, capture_output=True, text=True, cwd=ROOT, creationflags=BELOW_NORMAL)
            now = pd.read_csv(out)
            out.unlink()
            m = r.drop_duplicates("steps").merge(now.drop_duplicates("steps"), on="steps", suffixes=("_rec", "_now"))  # the first checkpoint repeats
            same = bool(((m.nash_conv_rec == m.nash_conv_now) & (m.nash_conv_last_rec == m.nash_conv_last_now)).all()) and len(m) == r.steps.nunique()
            rows.append({"game": g, "signal": sig, "binary": name, "identical_to_recorded": same,
                         "nc_5000_rec": r[r.steps == r.steps.max()].nash_conv.iloc[0], "nc_5000_now": now[now.steps == now.steps.max()].nash_conv.iloc[0]})
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f11-mech-bisect.csv", index=False, float_format="%.17g")
    print(d.to_string())


# ---------------------------------------------------------------- the sequence form


class Seq:
    """A game's sequence form (internal numbering of topic 03's engine) with the maps from the
    lab's (infoset, action) to it and the counterfactual-reach matrices"""

    def __init__(self, name):
        base = name.partition("+scale:")[0]
        raw = t03.export(name)
        nodes, children, chance, player = raw
        game = prototype.Game.__new__(prototype.Game)
        game.name = name
        game.sf = equilibria.SequenceForm(*raw)
        game.tp = [prototype.Treeplex(game.sf, 0), prototype.Treeplex(game.sf, 1)]
        values = [n[4] for n in nodes if n[0] == 0]
        game.range = max(values) - min(values)
        self.eng = t03.Engine(game)
        self.range = game.range
        self.base = base
        sf = game.sf
        px = self.eng.px
        # lab action order: infosets in id order, actions in edge order
        self.n_inf = len(player)
        acts = np.zeros(self.n_inf, dtype=np.int64)
        for p in (0, 1):
            for inf, k in sf.actions.items():
                if sf.parent[p].get(inf) is not None:
                    acts[inf] = k
        self.acts = acts
        self.offset = np.concatenate([[0], np.cumsum(acts)[:-1]])
        self.owner = np.full(self.n_inf, -1)
        for p in (0, 1):
            for inf in sf.parent[p]:
                self.owner[inf] = p
        # per player: the lab's global action index of each internal sequence (1..n)
        self.act_of = []
        for p in (0, 1):
            a = np.full(px[p].n, -1, dtype=np.int64)
            for key, s in sf.seqs[p].items():
                if key is None:
                    continue
                inf, k = key
                a[px[p].inv[s]] = self.offset[inf] + k
            self.act_of.append(a)
        # counterfactual reach: B_p (internal infosets x opponent internal sequences) of chance weights
        inf_of = [{int(l): k for k, l in enumerate(np.array([game.tp[p].ids[i] for i in px[p].order]))} for p in (0, 1)]
        seq_int = [{key: int(px[p].inv[s]) for key, s in sf.seqs[p].items() if key is not None} for p in (0, 1)]
        rows, cols, vals = [[], []], [[], []], [[], []]
        stack = [(0, 1.0, 0, 0)]
        while stack:
            i, c, s0, s1 = stack.pop()
            kind, first, edges, inf, value = nodes[i]
            if kind == 0:
                continue
            if kind == 1:
                for e in range(first, first + edges):
                    if chance[e] > 0:
                        stack.append((children[e], c * chance[e], s0, s1))
                continue
            p = kind - 2
            rows[p].append(inf_of[p][inf])
            cols[p].append(s1 if p == 0 else s0)
            vals[p].append(c)
            for a, e in enumerate(range(first, first + edges)):
                s = seq_int[p][(inf, a)]
                stack.append((children[e], c, s, s1) if p == 0 else (children[e], c, s0, s))
        self.B = [csr_matrix((vals[p], (rows[p], cols[p])), shape=(len(px[p].lens), px[1 - p].n)) for p in (0, 1)]
        self.n_actions = int(acts.sum())

    def plans(self, flat):
        """flat: played probabilities in lab action order -> (behaviour, plan) per player"""
        out = []
        for p in (0, 1):
            px = self.eng.px[p]
            sig = np.ones(px.n)
            sig[1:] = flat[self.act_of[p][1:]]
            out.append((sig, px.plan(sig)))
        return out

    def best_response(self, p, g, prev, delta):
        """p's sticky best response against utilities g: per internal infoset the chosen
        internal sequence; prev the last choices (or None)"""
        px = self.eng.px[p]
        u = g.copy()
        choice = np.zeros(len(px.lens), dtype=np.int64)
        for k0, k1, s0, s1, off, par in reversed(px.levels):
            seg = u[s0:s1]
            mx = np.maximum.reduceat(seg, off)
            rep = np.repeat(mx, px.lens[k0:k1])
            # first action at the max
            idx = np.arange(s0, s1)
            at_max = np.where(seg >= rep, idx, np.iinfo(np.int64).max)
            best = np.minimum.reduceat(at_max, off)
            if prev is not None:
                pc = prev[k0:k1]
                keep = u[pc] >= mx - delta
                best = np.where(keep, pc, best)
            choice[k0:k1] = best
            v = u[best]
            u += np.bincount(par, weights=v, minlength=px.n)
        x = np.zeros(px.n)
        x[0] = 1.0
        onehot = np.zeros(px.n)
        onehot[choice] = 1.0
        for k0, k1, s0, s1, off, par in px.levels:
            x[s0:s1] = x[px.seq_parent[s0:s1]] * onehot[s0:s1]
        return choice, x, u[0]


def measure(sq, flats, delta):
    """per pass of a window: churn (L1 over kept sequences, both players), the share of kept
    reached infosets whose choice changed, the played profile's NashConv over the range"""
    eng = sq.eng
    prev = [None, None]
    prev_x = [None, None]
    prev_keep = [None, None]
    rows = []
    for t, flat in enumerate(flats):
        pl = sq.plans(flat)
        churn = 0.0
        changed = 0
        counted = 0
        nc = 0.0
        grads = [eng.gradient(p, pl[1 - p][1]) for p in (0, 1)]
        if isinstance(delta, str):
            # relative: a fraction of this pass's exact NashConv (non-sticky best responses)
            exact = sum(sq.best_response(p, grads[p], None, 0.0)[2] for p in (0, 1))
            tol = float(delta.partition(":")[2]) * max(exact, 0.0)
        else:
            tol = delta * sq.range
        for p in (0, 1):
            px = eng.px[p]
            y = pl[1 - p][1]
            g = grads[p]
            choice, x, val = sq.best_response(p, g, prev[p], tol)
            nc += val
            reach = sq.B[p] @ y
            keep = reach >= REACH
            if prev[p] is not None:
                both = keep & prev_keep[p]
                kept_seq = both[px.seq_inf[1:]]
                d = np.abs(x[1:] - prev_x[p][1:])
                churn += float(d[kept_seq].sum())
                reached = prev_x[p][px.parent] > 0
                m = both & reached
                changed += int((choice[m] != prev[p][m]).sum())
                counted += int(m.sum())
            prev[p], prev_x[p], prev_keep[p] = choice, x, keep
        if isinstance(delta, str):
            nc = exact
        rows.append((t, churn, changed, counted, nc / sq.range))
    return pd.DataFrame(rows, columns=["t", "churn", "changed", "counted", "nc"])


def read_window(path, rule_label, sq):
    """lab cycle's action file -> per pass, the played probabilities in lab action order"""
    d = pd.read_csv(path, usecols=["rule", "step", "infoset", "action", "sigma"], dtype={"rule": str})
    d = d[d.rule == rule_label]
    steps = np.sort(d.step.unique())
    d = d.sort_values(["step", "infoset", "action"])
    glob = sq.offset[d.infoset.to_numpy()] + d.action.to_numpy()
    flats = np.zeros((len(steps), sq.n_actions))
    si = np.searchsorted(steps, d.step.to_numpy())
    flats[si, glob] = d.sigma.to_numpy()
    return steps, flats


# ---------------------------------------------------------------- windows

_SEQ = {}
_SEQ_LOCK = threading.Lock()


def seq_of(name):
    with _SEQ_LOCK:
        if name not in _SEQ:
            _SEQ[name] = Seq(name)
        return _SEQ[name]


def cycle(tag, game, rules, steps, kick=None):
    """one lab cycle process; returns per (rule) the window's summary rows; per-pass rows to SCRATCH"""
    TMP.mkdir(parents=True, exist_ok=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    out = TMP / f"{tag}.csv"
    args = ["cycle", "--games", game, "--algos", ",".join(RULES[r] for r in rules), "--steps", steps, "--window", WINDOW,
            "--jobs", "1", "--nc", "plain", "--out", out]
    if any(r == "swapped" for r in rules):
        args += ["--pace-signal", SIGNALS]
    if kick is not None:
        args += ["--kick", f"{kick[0]}:{steps}:{kick[1]}"]
    t0 = time.time()
    text = lab(*args)
    secs = time.time() - t0
    printed = {}
    for line in text.splitlines():
        m = re.match(r"(.+?) (\S+): last iterate's NashConv (\S+) at (\d+) and (\S+) at (\d+)", line)
        if m:
            printed[m.group(2)] = (float(m.group(3)), float(m.group(5)))
    sq = seq_of(game)
    rows = []
    for r in rules:
        label = RULES[r]
        steps_seen, flats = read_window(out, label, sq)
        per = []
        for dk, dv in DELTAS.items():
            m = measure(sq, flats, dv)
            m["delta"] = dk
            per.append(m)
        per = pd.concat(per)
        per.insert(0, "rule", r)
        per.insert(0, "tag", tag)
        per.to_csv(SCRATCH / f"{tag}-{r}.csv.gz", index=False, float_format="%.6g")
        for dk in DELTAS:
            x = per[(per.delta == dk) & (per.t > 0)]
            rows.append({"tag": tag, "game": game.partition("+scale:")[0], "copy": "scaled" if "+scale:" in game else "plain",
                         "rule": r, "T": int(steps), "kick": "" if kick is None else f"{kick[0]}:{kick[1]}", "delta": dk,
                         "churn_per_100": 100 * x.churn.mean(), "changed_share": x.changed.sum() / max(x.counted.sum(), 1),
                         "counted": int(x.counted.sum()), "played_nc_mean": per[per.delta == dk].nc.mean(),
                         "last_nc_T": printed.get(label, (np.nan, np.nan))[0], "last_nc_TW": printed.get(label, (np.nan, np.nan))[1],
                         "passes": len(steps_seen), "seconds": secs})
    out.unlink(missing_ok=True)
    out.with_suffix(".infosets.csv").unlink(missing_ok=True)
    return rows


def run_tasks(name, tasks):
    """tasks: (tag, game, rules, steps, kick); summary rows appended to results/f11-mech-windows.csv
    (a task whose tag is there already is skipped)"""
    path = RESULTS / "f11-mech-windows.csv"
    done = set(pd.read_csv(path).tag) if path.exists() else set()
    todo = [t for t in tasks if t[0] not in done]
    lock = threading.Lock()
    state = {"next": 0, "running": 0, "done": 0}
    limit = [allowed(0)]
    stamp = [time.time()]

    def worker(task):
        t0 = time.time()
        try:
            rows = cycle(*task)
            with lock:
                df = pd.DataFrame(rows)
                df.to_csv(path, mode="a", header=not path.exists(), index=False, float_format="%.6g")
        except Exception as e:  # noqa: BLE001
            print(f"  FAILED {task[0]}: {e}", flush=True)
        finally:
            with lock:
                state["running"] -= 1
                state["done"] += 1
                print(f"  {name} {state['done']}/{len(todo)}: {task[0]} {time.time() - t0:.0f}s", flush=True)

    threads = []
    while True:
        with lock:
            if state["next"] >= len(todo):
                break
            running = state["running"]
        if time.time() - stamp[0] > 120:
            limit[0] = allowed(running)
            stamp[0] = time.time()
        if running >= limit[0]:
            time.sleep(0.5)
            continue
        with lock:
            task = todo[state["next"]]
            state["next"] += 1
            state["running"] += 1
        th = threading.Thread(target=worker, args=(task,))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()


def games():
    w = pd.read_csv(RESULTS / "f11-mech-games.csv")
    return list(w[w.selected].game)


def select():
    """adds this binary's swapped score (p3now) to f11-mech-games.csv and keeps the games still
    2x or more worse than UCF's recorded run"""
    spec = importlib.util.spec_from_file_location("t11_pace_an", ROOT / "analysis" / "t11_pace.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    now = pd.read_csv(RESULTS / "f11-p3now.csv")
    now["signal"] = now.signal.fillna("")
    now["rule"] = [m.label(r, s) for r, s in zip(now.rule, now.signal)]
    sn = e10.scores(now, STEPS)
    w = pd.read_csv(RESULTS / "f11-mech-games.csv").set_index("game")
    w["deciding_now"] = [sn.loc[g, "free exact C=8.85"] if r.lp else sn.loc[g, "free cheap C=8.85"] for g, r in w.iterrows()]
    w["log_ratio_now"] = w.deciding_now - w.UCF
    w["selected"] = w.log_ratio_now > np.log10(2)
    w.to_csv(RESULTS / "f11-mech-games.csv")
    print(w[["UCF", "deciding", "deciding_now", "log_ratio_now", "selected"]].to_string())


def big(game):
    sizes = pd.read_csv(RESULTS / "e4-corpus.csv").set_index("game")
    return (sizes.infosets_p1 + sizes.infosets_p2).get(game.partition("+scale:")[0], 0) > 5000


# ---------------------------------------------------------------- parts


def check():
    """the Python best response against lab run's nash_conv_last: pdcfr+ (no checks, so its
    iteration count is its checkpoint), --diag at 1,000 gives the current strategy"""
    rows = []
    TMP.mkdir(parents=True, exist_ok=True)
    for g in ["leduc:cap=1", "signal:seed=19", "goofspiel:5:order=fixed:info=winners:payoff=points"]:
        out, diag = TMP / f"check-{safe(g)}.csv", TMP / f"check-{safe(g)}.diag.csv"
        for p in (out, diag):
            p.unlink(missing_ok=True)
        lab("run", "--jobs", "1", "--games", g, "--algos", "pdcfr+", "--est", "full", "--steps", "1000", "--points", "1",
            "--nc", "plain", "--out", out, "--diag", diag, "--diag-every", "1000")
        r = pd.read_csv(out)
        nc_lab = r[r.steps == 1000].nash_conv_last.iloc[0]
        d = pd.read_csv(diag)
        d = d[d.step == 1000].sort_values("infoset")
        sq = seq_of(g)
        flat = np.zeros(sq.n_actions)
        for q in d.itertuples():
            vals = [float(v) for v in str(q.sigma).split(";")]
            flat[sq.offset[q.infoset]:sq.offset[q.infoset] + len(vals)] = vals
        m = measure(sq, [flat], 0.0)
        nc_py = m.nc.iloc[0] * sq.range
        rows.append({"game": g, "nash_conv_last_lab": nc_lab, "nash_conv_python": nc_py, "relative_gap": abs(nc_py - nc_lab) / max(nc_lab, 1e-300)})
        for p in (out, diag):
            p.unlink(missing_ok=True)
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "f11-mech-check.csv", index=False, float_format="%.17g")
    print(d.to_string())


def flat_and_sharp(game):
    """the flattest and the most punishable infosets with own reach >= 1e-3 at the LP's equilibrium"""
    s = pd.read_csv(RESULTS / "t02-infosets.csv.gz")
    s = s[(s.profile == "star_int") & (s.game == game) & (s.actions >= 2) & (s.own_reach >= 1e-3)].copy()
    s["v"] = s.punish.fillna(-np.inf)
    s = s.sort_values(["v", "own_reach"], ascending=[True, False])
    return int(s.infoset.iloc[0]), int(s.sort_values(["v", "own_reach"], ascending=[False, False]).infoset.iloc[0])


def validity():
    tasks = []
    for g in V1_GAMES:
        for t in V1_T:
            tasks.append((f"v1-{safe(g)}-T{t}", g, ["ucf"], t, None))
    for g in V2_GAMES:
        flat, sharp = flat_and_sharp(g)
        for t in (300, STEPS):
            for name, inf in (("flat", flat), ("sharp", sharp)):
                tasks.append((f"v2-{safe(g)}-T{t}-{name}{inf}", g, ["ucf"], t, (inf, 0.01)))
            tasks.append((f"v2-{safe(g)}-T{t}-none", g, ["ucf"], t, None))
    run_tasks("validity", tasks)


def windows():
    tasks = []
    for g in games():
        for name in (g, f"{g}+scale:{SCALE}"):
            copy = "s" if "+scale" in name else "p"
            if big(name):
                for r in RULES:
                    tasks.append((f"w-{safe(g)}-{copy}-{r}", name, [r], STEPS, None))
            else:
                tasks.append((f"w-{safe(g)}-{copy}", name, list(RULES), STEPS, None))
    tasks.sort(key=lambda t: not big(t[1]))
    run_tasks("windows", tasks)


def probe(name, steps):
    """UCF's last-iterate NashConv over the range after `steps` iterations, as lab cycle counts
    them (solver steps; lab run's budget also counts each restart check as an iteration)"""
    tag = f"probe-{safe(name)}-{steps}"
    out = TMP / f"{tag}.csv"
    text = lab("cycle", "--games", name, "--algos", UCF, "--steps", steps, "--window", 1, "--jobs", 1, "--nc", "plain", "--out", out)
    out.unlink(missing_ok=True)
    out.with_suffix(".infosets.csv").unlink(missing_ok=True)
    m = re.search(r": last iterate's NashConv (\S+) at (\d+)", text)
    return float(m.group(1))


GRID = sorted({int(round(10 ** (k / 50))) for k in range(50, 186)} | {STEPS})
GRID = [t for t in GRID if t <= STEPS]


def matched():
    """UCF's window at matched NashConv: t* = the first iteration count on a 50-a-decade grid
    (lab cycle's units) whose last-iterate NashConv is at or below the swapped rule's after 5,000
    iterations (its main window's printed value). The search starts from lab run's curve (budget
    units, results/f11-mech-curves.csv: the first checkpoint at or below the target), then steps
    down the grid while the probe stays at or below the target, or up until it gets there (5,000
    if never: 'reached' False). results/f11-mech-match.csv; the windows go to f11-mech-windows.csv
    with tags m-..."""
    w = pd.read_csv(RESULTS / "f11-mech-windows.csv")
    sw = w[(w.rule == "swapped") & (w["T"] == STEPS) & (w.kick.isna()) & (w.delta == "d9") & w.tag.str.startswith("w-")]
    curves = []
    jobs = []
    TMP.mkdir(parents=True, exist_ok=True)
    for g in games():
        for name in (g, f"{g}+scale:{SCALE}"):
            copy = "scaled" if "+scale" in name else "plain"
            target = sw[(sw.game == g) & (sw["copy"] == copy)].last_nc_T
            if target.empty:
                continue
            out = TMP / f"curve-{safe(name)}.csv"
            if not out.exists():
                lab("run", "--jobs", "1", "--games", name, "--algos", UCF, "--est", "full", "--steps", STEPS, "--points", "50",
                    "--nc", "plain", "--out", out)
            c = pd.read_csv(out)
            c["rel_last"] = c.nash_conv_last / seq_of(name).range
            c["game"], c["copy"] = g, copy
            curves.append(c[["game", "copy", "steps", "rel_last", "nash_conv", "nash_conv_last"]])
            hit = c[c.rel_last <= target.iloc[0]]
            jobs.append((g, name, copy, float(target.iloc[0]), int(hit.steps.iloc[0]) if len(hit) else STEPS))
    pd.concat(curves).to_csv(RESULTS / "f11-mech-curves.csv", index=False, float_format="%.6g")
    lock = threading.Lock()
    found = []
    state = {"next": 0}

    def search(job):
        g, name, copy, target, budget = job
        i = max(k for k, t in enumerate(GRID) if t <= budget)
        seen = {}

        def nc(k):
            if k not in seen:
                seen[k] = probe(name, GRID[k])
            return seen[k]
        if nc(i) <= target:
            while i > 0 and nc(i - 1) <= target:
                i -= 1
            reached = True
        else:
            while i < len(GRID) - 1 and nc(i) > target:
                i += 1
            reached = nc(i) <= target
        before = nc(i - 1) if i > 0 else np.nan
        return dict(game=g, copy=copy, target=target, run_budget=budget, t_star=GRID[i], reached=reached, nc_t_star=nc(i),
                    t_before=GRID[i - 1] if i > 0 else np.nan, nc_before=before, probes=len(seen))

    def worker():
        while True:
            with lock:
                if state["next"] >= len(jobs):
                    return
                job = jobs[state["next"]]
                state["next"] += 1
            r = search(job)
            with lock:
                found.append(r)
                print(f"  match {len(found)}/{len(jobs)}: {r['game']} {r['copy']} t*={r['t_star']} ({r['probes']} probes)", flush=True)

    threads = [threading.Thread(target=worker) for _ in range(allowed(0))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    match = pd.DataFrame(found).sort_values(["game", "copy"])
    match.to_csv(RESULTS / "f11-mech-match.csv", index=False, float_format="%.6g")
    tasks = [(f"m-{safe(r.game)}-{r.copy[0]}", r.game if r.copy == "plain" else f"{r.game}+scale:{SCALE}", ["ucf"], int(r.t_star), None)
             for r in match.itertuples()]
    run_tasks("matched", tasks)


def pacecount():
    """how often each rule's pace shrank and lifted over 5,000 iterations (lab cycle's own count),
    UCF and the swapped rule on the selected games, both copies; results/f11-mech-pace.csv"""
    jobs = [(g, name) for g in games() for name in (g, f"{g}+scale:{SCALE}")]
    lock = threading.Lock()
    rows = []
    state = {"next": 0}

    def worker():
        while True:
            with lock:
                if state["next"] >= len(jobs):
                    return
                g, name = jobs[state["next"]]
                state["next"] += 1
            out = TMP / f"pace-{safe(name)}.csv"
            text = lab("cycle", "--games", name, "--algos", f"{UCF},{SWAPPED}", "--steps", STEPS, "--window", 1, "--jobs", 1,
                       "--nc", "plain", "--pace-signal", SIGNALS, "--out", out)
            out.unlink(missing_ok=True)
            out.with_suffix(".infosets.csv").unlink(missing_ok=True)
            for line in text.splitlines():
                m = re.match(r"(.+?) (\S+): last iterate's NashConv (\S+) at (\d+) .*?; pace: (\d+) shrinks, (\d+) lifts", line)
                if m:
                    with lock:
                        rows.append(dict(game=g, copy="scaled" if "+scale:" in name else "plain",
                                         rule="ucf" if m.group(2) == UCF else "swapped", last_nc=float(m.group(3)),
                                         shrinks=int(m.group(5)), lifts=int(m.group(6))))

    TMP.mkdir(parents=True, exist_ok=True)
    threads = [threading.Thread(target=worker) for _ in range(allowed(0))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    d = pd.DataFrame(rows).sort_values(["game", "copy", "rule"])
    d.to_csv(RESULTS / "f11-mech-pace.csv", index=False)
    print(d.pivot_table(index=["game", "copy"], columns="rule", values=["shrinks", "lifts"]).to_string())


def units():
    """lab cycle counts iterations (solver steps); lab run's budget also counts each restart
    check as an iteration. Check: cycle's last iterate after I iterations equals lab run's at the
    budget where its diag says the solver had taken I steps; results/f11-mech-units.csv"""
    rows = []
    TMP.mkdir(parents=True, exist_ok=True)
    for g in ["leduc:cap=1", "signal:seed=34"]:
        diag = TMP / f"units-{safe(g)}.diag.csv"
        out = TMP / f"units-{safe(g)}.csv"
        lab("run", "--jobs", "1", "--games", g, "--algos", UCF, "--est", "full", "--steps", 1500, "--points", 1, "--nc", "plain",
            "--diag", diag, "--diag-every", 100, "--out", out)
        d = pd.read_csv(diag, usecols=["step", "work"]).drop_duplicates()
        diag.unlink()
        out.unlink()
        rng = seq_of(g).range
        for it in (100, 1000):
            work = int(d[d.step == it].work.iloc[0])
            lab("run", "--jobs", "1", "--games", g, "--algos", UCF, "--est", "full", "--steps", work, "--points", 1, "--nc", "plain",
                "--out", out)
            r = pd.read_csv(out).iloc[-1]
            out.unlink()
            cyc = probe(g, it)
            rows.append(dict(game=g, iterations=it, budget=work, run_last_rel=f"{r.nash_conv_last / rng:.3e}", cycle_last_rel=f"{cyc:.3e}",
                             equal=f"{r.nash_conv_last / rng:.3e}" == f"{cyc:.3e}"))
    t = pd.DataFrame(rows)
    t.to_csv(RESULTS / "f11-mech-units.csv", index=False)
    print(t.to_string())


def p3now():
    """P3's swapped rule as this binary runs it (af0b492's guard floors the pace's product at 1e-200,
    which the recorded runs predate): free exact signals on half B's 67 LP games and free cheap ones
    on all 96, `lab run --jobs 1 --nc plain` at 5,000 as experiments/t11_pace.py ran them;
    results/f11-p3now.csv"""
    spec = importlib.util.spec_from_file_location("t11_pace_run", ROOT / "experiments" / "t11_pace.py")
    run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run)
    _, b = run.halves()
    lp = run.lp_games()
    parts = SCRATCH.parent / "p3now"
    parts.mkdir(parents=True, exist_ok=True)
    tasks = [(g, "t11-signals-exact") for g in run.by_size([g for g in b if g in lp])]
    tasks += [(g, "t11-signals-cheap") for g in run.by_size(b)]
    lock = threading.Lock()
    state = {"next": 0}

    def worker():
        while True:
            with lock:
                if state["next"] >= len(tasks):
                    return
                i = state["next"]
                state["next"] += 1
            g, sig = tasks[i]
            out = parts / f"{i}.csv"
            if out.exists():
                continue
            tmp = parts / f"{i}.tmp.csv"
            tmp.unlink(missing_ok=True)
            lab("run", "--jobs", "1", "--games", g, "--algos", SWAPPED, "--est", "full", "--steps", STEPS, "--points", "4",
                "--nc", "plain", "--pace-signal", RESULTS / f"{sig}.tsv", "--out", tmp)
            tmp.rename(out)

    threads = [threading.Thread(target=worker) for _ in range(allowed(0))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    frames = []
    for i, (g, sig) in enumerate(tasks):
        d = pd.read_csv(parts / f"{i}.csv")
        frames.append(d.assign(signal=sig))
    pd.concat(frames).to_csv(RESULTS / "f11-p3now.csv", index=False)
    print(f"wrote results/f11-p3now.csv: {len(tasks)} runs")


def main():
    lower_priority()
    for part in sys.argv[1:]:
        {"games": write_games, "repro": repro, "check": check, "validity": validity, "windows": windows, "matched": matched,
         "p3now": p3now, "select": select, "units": units, "bisect": bisect, "pacecount": pacecount}[part]()


if __name__ == "__main__":
    main()
