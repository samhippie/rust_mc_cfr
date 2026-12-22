"""Topic 18's question on UCF: with the prediction held at 0 on some infosets, do rotations persist between restarts?

    python experiments/t18_ucf.py       -> results/t18-ucf.csv, t18-ucf-stretches.csv (.csv.gz); windows on F:

`lab cycle` records UCF pass by pass on five settled duels (pass 1,001 to 5,000, two copies). The window is cut at its
restarts: passes after which some infoset's regrets are not the pass's own update times one factor (the pace's). In each
stretch of at least 60 passes the state is read in the closed form's modes, taken at the equilibrium nearest to the
stretch's last strategies on its support, with the stretch's median sums; amplitudes are of R/S, which a rescaling of the
sum leaves alone. Per mode, all rates in e-folds a pass:
  measured    minus the slope of log amplitude over the stretch
  law         h^2 (u.Theta_0 u + v.Theta_1 v) / 2, first order in h^2, Theta the mean prediction scales over the stretch
  full        h^2, the same with every prediction on (theta = 1)
and per window how much of the last iterate's fall in log NashConv came within stretches and how much at restarts.
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import t18_map as M  # noqa: E402
import t18_runs as Q  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

t03 = M.t03
OUT = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/t18/ucf")
UCF = "pdcfr+/gainp:10:0.6/pace:0.1:undo/pacecap:100:0.001/restart-avg:0.5:1.5/extrapolate:10:10/sparse"
GAMES = ["duel:seed=9", "duel:seed=64", "duel:seed=56", "duel:seed=10", "duel:seed=55"]
START, WINDOW, SHORT = 1000, 4000, 60


def record(game, k):
    f = OUT / f"{game.replace(':', '_').replace('=', '')}-{k}.csv"
    if not f.exists():
        g = game if k == "1" else f"{game}+scale:{k}"
        r = subprocess.run([str(t03.LAB), "cycle", "--jobs", "1", "--games", g, "--algos", UCF, "--steps", str(START), "--window", str(WINDOW), "--out", str(f)],
                           capture_output=True, text=True, creationflags=0x00004000)
        if r.returncode:
            raise RuntimeError(r.stderr)
    return f


def load(game, k):
    f = record(game, k)
    eng = M.engine(game, k)
    a = pd.read_csv(f, usecols=["step", "infoset", "action", "instant", "regret"])
    i = pd.read_csv(f.with_suffix(".infosets.csv"), usecols=["step", "infoset", "player", "scale"])
    a["player"] = a.infoset.map(i.drop_duplicates("infoset").set_index("infoset").player)
    s0, n = a.step.min(), a.step.nunique()
    R, m, th = [], [], []
    for p in (0, 1):
        px = eng.px[p]
        where = {key: int(px.inv[s]) for key, s in eng.game.sf.seqs[p].items() if key is not None}
        y = a[a.player == p]
        col = np.array([where[(q, b)] for q, b in zip(y.infoset, y.action)])
        for name, box in (("regret", R), ("instant", m)):
            v = np.zeros((n, px.n))
            v[y.step.to_numpy() - s0, col] = y[name].to_numpy()
            box.append(v)
        ids = {v: j for j, v in enumerate(Q.infoset_ids(eng, p))}
        y = i[i.player == p]
        v = np.ones((n, len(ids)))
        v[y.step.to_numpy() - s0, [ids[q] for q in y.infoset]] = y.scale.to_numpy()
        th.append(np.concatenate([np.zeros((n, 1)), v[:, px.seq_inf[1:]]], axis=1))
    return eng, s0, n, R, m, th


def one(game, k):
    eng, s0, n, R, m, th = load(game, k)
    px = eng.px
    sig = [np.stack([px[p].match(R[p][t] + th[p][t] * m[p][t]) for t in range(n)]) for p in (0, 1)]
    S = [np.stack([px[p].positive_sum(R[p][t]) for t in range(n)]) for p in (0, 1)]
    nc = np.array([eng.nash_conv([px[p].plan(sig[p][t]) for p in (0, 1)]) / eng.range for t in range(n)])
    cut = []
    for t in range(n - 1):
        for p in (0, 1):
            e = np.maximum(R[p][t] * t03.d(s0 + t) + m[p][t + 1], 0.0)
            se = px[p].positive_sum(e)
            f = np.divide(S[p][t + 1], se, out=np.ones(len(se)), where=se > 0)[px[p].seq_inf]
            if (np.abs(R[p][t + 1] - e * f) > 1e-6 * np.maximum(S[p][t + 1][px[p].seq_inf], 1e-300)).any():
                cut.append(t + 1)
                break
    edges = [0] + cut + [n]
    rows, done = [], nc > 1e-12
    within = across = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        if a and nc[a] > 1e-12 and nc[a - 1] > 1e-12:
            across += np.log10(nc[a - 1] / nc[a])
        if nc[b - 1] > 1e-12:
            within += np.log10(nc[a] / nc[b - 1])
        if b - a < SHORT or nc[b - 1] < 1e-12:
            continue
        last = [sig[p][b - 1] for p in (0, 1)]
        on = M.support(eng, last)
        if any(not np.array_equal(M.support(eng, [sig[p][t] for p in (0, 1)])[q], on[q]) for t in range(a, b) for q in (0, 1)):
            continue
        Sm = [np.median(S[p][a:b], axis=0) for p in (0, 1)]
        L = M.Local(eng, on, last, Sm)
        s_eq, _ = L.equilibrium()
        L = M.Local(eng, on, s_eq, Sm)
        h = L.svd()
        T = [th[p][a:b].mean(axis=0)[L.idx[p]] for p in (0, 1)]
        amp = []
        for t in range(a, b):
            q = [R[p][t] * np.divide(Sm[p], S[p][t], out=np.zeros(len(Sm[p])), where=S[p][t] > 0)[px[p].seq_inf] for p in (0, 1)]
            y, _ = L.modes(q, [np.zeros(px[p].n) for p in (0, 1)])
            amp.append(np.hypot(y[:, 0], y[:, 2]))
        amp, x = np.array(amp), np.arange(b - a)
        for j in range(L.rank):
            y = np.log(amp[:, j])
            c = np.polyfit(x, y, 1)
            law = h[j] ** 2 * ((L.U[:, j] ** 2 * T[0]).sum() + (L.Vt[j] ** 2 * T[1]).sum()) / 2
            rows.append({"game": game, "copy": k, "from": s0 + a, "passes": b - a, "mode": j + 1, "modes": L.rank, "h": h[j], "turns": h[j] * (b - a) / 2 / np.pi,
                         "measured": -c[0], "r2": 1 - np.var(y - np.polyval(c, x)) / max(np.var(y), 1e-300), "law": law, "full": h[j] ** 2,
                         "amp_first": amp[0, j], "amp_last": amp[-1, j], "share_first": amp[0, j] ** 2 / (amp[0] ** 2).sum(), "nc_first": nc[a], "nc_last": nc[b - 1]})
    held = np.concatenate([th[p][:, 1:] for p in (0, 1)], axis=1)
    res = {"game": game, "copy": k, "restarts": len(cut), "nc_start": nc[0], "nc_end": nc[-1], "passes_above_1e-12": int(done.sum()),
           "decades_within": within, "decades_at_restarts": across, "stretches_read": len({r["from"] for r in rows}), "theta_mean": held.mean(), "theta_zero_share": (held == 0).mean()}
    return res, rows


if __name__ == "__main__":
    t03.lower_priority()
    OUT.mkdir(parents=True, exist_ok=True)
    A, B = [], []
    for g in GAMES:
        for k in ("1", "1.0000000001"):
            r, s = one(g, k)
            A.append(r)
            B += s
            print(r, flush=True)
    Q.write("t18-ucf", A)
    Q.write("t18-ucf-stretches", B, "%.8g")
