"""Topic 03 follow-up 5: a local fix at one cycling infoset

    python experiments/f03_local.py run [JOBS]       the runs (parts on F:)
    python experiments/f03_local.py collect          merge into results/f03-local.csv

Topic 03's engine (experiments/t03_neartie.py `Run`, `pdcfr+` as `lab run`), changed at one
infoset only, from the end of iteration START = 1,000 on:

- `mass:M`: the infoset's regret sums are multiplied by M once (its normaliser S grows M
  times, so E12's cycle gain g = k / S falls M times; the prediction keeps its size, so its
  weight against S falls too);
- `theta0`: the infoset's prediction is zeroed every iteration (it plays the matched
  discounted regret sums alone), which moves the model's cycle threshold 2 / (1 + 2 theta)
  from 2/3 to 2.

The infoset: the one whose action cycles longest in topic 03's run and changes support status
last (results/t03-runs.csv `last_infoset`, results/t03-cycles.csv): P2's infoset 34 on
leduc+skew:2:883+drop:0.25:838 and P2's infoset 54 on leduc:cap=1 (the tree's infoset numbers).

Rounding copies: payoffs times K (scale-free for pdcfr+ and for both changes), K = 1,
1.0000000001, 0.9999999999, 1.0000000002, 0.9999999998; the baseline (no change) on the same
five copies.

Each run goes on to max(1.5 T_conv, T_conv + 2000), at most 1,000,000 (T_conv: the first
checkpoint, 16 a decade, with last-iterate NashConv at most 1e-13 of the range); T_settle is the
last iteration any tracked action changed support status (topic 03's definition, the tracked
actions those at infosets the final iterate reaches by its own play).
"""

import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "experiments"))
import t03_neartie as t03  # noqa: E402

RESULTS = ROOT / "results"
PARTS = Path("F:/claude-hdd-scratch/rust_mc_cfr-lab/f03/local")
START = 1000
BUDGET = 1_000_000
TARGETS = {"leduc+skew:2:883+drop:0.25:838": (1, 34), "leduc:cap=1": (1, 54)}
VARIANTS = ["none", "mass:10", "theta0"]
COPIES = ["1", "1.0000000001", "0.9999999999", "1.0000000002", "0.9999999998"]


class LocalRun(t03.Run):
    def __init__(self, eng, player, seqs, variant):
        super().__init__(eng, "pdcfr+")
        self.player, self.seqs, self.variant = player, seqs, variant

    def step(self):
        """t03's Run.step (pdcfr+) with the change applied to the treated infoset right after
        its player's regret update"""
        eng, px = self.eng, self.eng.px
        self.t += 1
        t = self.t
        if t > 1:
            f = t03.d(t - 1)
            self.R = [r * f for r in self.R]
        sig = [px[p].match(self.R[p] + self.m[p]) for p in (0, 1)]
        plans = [px[p].plan(sig[p]) for p in (0, 1)]
        for p in (0, 1):
            r, _ = px[p].regrets(sig[p], eng.gradient(p, plans[1 - p]))
            self.R[p] = np.maximum(self.R[p] + r, 0.0)
            self.m[p] = r.copy()
            self.inst[p] = r
            if p == self.player and t >= START:
                if self.variant == "theta0":
                    self.m[p][self.seqs] = 0.0
                elif self.variant.startswith("mass") and t == START:
                    self.R[p][self.seqs] *= float(self.variant.split(":")[1])
            sig[p] = px[p].match(self.R[p] + self.m[p])
            plans[p] = px[p].plan(sig[p])
        f = t03.d(t)
        self.sigma = [px[p].match(self.R[p] * f + self.m[p]) for p in (0, 1)]
        for k, tau in enumerate(t03.PLAYED):
            for p in (0, 1):
                now = self.sigma[p] > tau
                ch = np.flatnonzero(now != self.support[k][p])
                if len(ch):
                    self.last_flip[k][p][ch] = t
                    self.flips[k][p][ch] += 1
                    self.support[k][p] = now


def one(args):
    game, variant, k = args
    tag = f"{t03.safe(game)}__{variant.replace(':', '-')}__{k}"
    out = PARTS / f"{tag}.pkl"
    if out.exists():
        return tag
    t03.lower_priority()
    raw = t03.export(game)
    nodes, children, chance, player = raw
    if k != "1":
        nodes = [(kind, first, edges, inf, value * float(k) if kind == 0 else value) for kind, first, edges, inf, value in nodes]
    eng = t03.Engine(t03.build(game, (nodes, children, chance, player)))
    p, inf = TARGETS[game]
    px = eng.px[p]
    ids = eng.game.tp[p].ids
    kint = [kk for kk in range(len(px.order)) if int(ids[px.order[kk]]) == inf]
    assert len(kint) == 1
    kk = kint[0]
    seqs = np.arange(px.starts[kk], px.starts[kk] + px.lens[kk])
    r = LocalRun(eng, p, seqs, variant)
    mk = t03.marks(BUDGET)
    cps, conv, end = [], None, BUDGET
    t0 = time.time()
    flips_before = None
    while r.t < end:
        r.step()
        if r.t == START:
            flips_before = r.flips[0][p][seqs].copy()
        if r.t in mk or r.t == end:
            nc = eng.nash_conv(r.plans()) / eng.range
            cps.append({"t": r.t, "nc": nc})
            if conv is None and nc <= t03.FLOOR:
                conv = r.t
                end = min(BUDGET, max(int(1.5 * conv), conv + 2000))
                mk.add(end)
    z = r.plans()
    tr = t03.tracked(eng, z)
    ts, who = t03.settle_stats(r, tr)
    # the last change and its infoset; the last change outside the treated infoset
    lf_out = 0
    for q in (0, 1):
        lf = np.where(tr[q], r.last_flip[0][q], 0)
        if q == p:
            lf[seqs] = 0
        lf_out = max(lf_out, int(lf.max()))
    lasts = sorted({(q, int(eng.game.tp[q].ids[eng.px[q].order[eng.px[q].seq_inf[j]]])) for q, j in who})
    row = {"game": game, "variant": variant, "copy": k, "iterations": r.t, "converged": conv, "t_settle": ts,
           "settled": ts <= r.t * 2 / 3, "final_nc": cps[-1]["nc"], "nc_floored_2e15": max(cps[-1]["nc"], 2e-15),
           "last_infosets": ";".join(f"P{q + 1}I{i}" for q, i in lasts),
           "last_in_target": any((q == p and i == inf) for q, i in lasts),
           "t_settle_elsewhere": lf_out, "target_last_flip": int(r.last_flip[0][p][seqs].max()),
           "target_flips_after_start": int((r.flips[0][p][seqs] - flips_before).sum()) if flips_before is not None else np.nan,
           "seconds": time.time() - t0}
    PARTS.mkdir(parents=True, exist_ok=True)
    pickle.dump((row, [{"game": game, "variant": variant, "copy": k, **c} for c in cps]), open(out, "wb"))
    print(f"{tag}: conv {conv} settle {ts} (elsewhere {lf_out}, target last {row['target_last_flip']}) last {row['last_infosets']} "
          f"nc {cps[-1]['nc']:.1e} [{time.time() - t0:.0f}s]", flush=True)
    return tag


def run(jobs):
    tasks = [(g, v, k) for g in sorted(TARGETS, key=lambda g: g != "leduc:cap=1") for v in VARIANTS for k in COPIES]
    with Pool(jobs, initializer=t03.lower_priority) as pool:
        list(pool.imap_unordered(one, tasks))
    collect()


def collect():
    rows, traces = [], []
    for f in sorted(PARTS.glob("*.pkl")):
        a, b = pickle.load(open(f, "rb"))
        rows.append(a)
        traces += b
    pd.DataFrame(rows).to_csv(RESULTS / "f03-local.csv", index=False)
    pd.DataFrame(traces).to_csv(RESULTS / "f03-local-traces.csv", index=False)
    print(f"f03-local.csv: {len(rows)} runs")


if __name__ == "__main__":
    t03.lower_priority()
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif what == "collect":
        collect()
    else:
        raise SystemExit(__doc__)
