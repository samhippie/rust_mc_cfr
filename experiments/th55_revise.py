"""Topic T55 after its recount: checks for the revision of T55.md and T55-proofs.md, no lines.

    th55_revise.py pooled     both lots together, counted from the two case tables (mine and the recount's) by code of my own
    th55_revise.py wait       the recount's tables with two rotations: does "arrives at the same clock" get truer as the size falls? Arrival up to clock 20 at sizes 1e-2, 1e-3 and 3e-4
Output is added to results/th55-revise.md"""
import csv
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS, RECOUNT = HERE.parent / "results", HERE.parents[2] / "topics/theory/side-3/T55-recount"
say = []


def tell(*a):
    say.append(" ".join(map(str, a)))
    print(*a, flush=True)


def pooled():
    rng = np.random.default_rng(1_108_320)
    read = lambda p: list(csv.DictReader(open(p, encoding="utf-8")))
    mine = [dict(tree=r["tree"], kind=r["kind"], ladder=float(r["ladder_passes"]), quiet=float(r["quiet_passes"]), strict=float(r["strict_passes"])) for r in read(RESULTS / "th55-cases.csv") if float(r["size"]) == 1e-4]
    cap = lambda v: min(float(v), 10_000.0)
    other = [dict(tree=r["tree"], kind=r["kind"], ladder=cap(r["ladder"]), quiet=cap(r["quiet"])) for r in read(RECOUNT / "cases.csv") if float(r["size"]) == 1e-4 and r["kind"] in ("noise", "deal", "rare") and r["ladder"]]

    def show(S, stat):
        by = {}
        for c in S:
            by.setdefault(c["tree"], []).append(c)
        g = list(by.values())
        v = [np.median([stat(c) for i in rng.integers(len(g), size=len(g)) for c in g[i]]) for _ in range(4000)]
        return f"{np.median([stat(c) for c in S]):.2f} [{np.quantile(v, .025):.2f}, {np.quantile(v, .975):.2f}], {len(S)} cases, {len(g)} trees"
    plain, both = lambda c: c["quiet"] / c["ladder"], lambda c: c["quiet"] / min(200 + c["ladder"], 10_000)
    for name, S in (("mine", mine), ("the recount's", other), ("both", mine + other)):
        M, L = [c for c in S if max(c["ladder"], c["quiet"]) >= 200], [c for c in S if c["quiet"] > 200]
        slow = np.mean([(c["quiet"] if c["quiet"] <= 200 else min(200 + c["ladder"], 10_000)) > 1.5 * c["quiet"] for c in S])
        tell(f"{name}: all {len(S)} cases. Quiet UC over ladder {show(M, plain)}; never there: ladder {sum(c['ladder'] >= 10_000 for c in M)}, quiet UC {sum(c['quiet'] >= 10_000 for c in M)}")
        tell("   by kind:", "; ".join(f"{k} {show([c for c in M if c['kind'] == k], plain)}" for k in ("noise", "deal", "rare")))
        tell(f"   200 passes of quiet UC, then the ladder, where quiet UC isn't there by then: {show(L, both)}; over 1.5 times slower than quiet UC in {slow:.1%} of all; the ladder at once over 1.5 times slower in {np.mean([c['ladder'] > 1.5 * c['quiet'] for c in S]):.0%}")


def wait():
    sys.path.insert(0, str(RECOUNT))
    from proofs import Run, strengths, tables
    rng = np.random.default_rng(1_162_210)
    tables(6000, 4, 4, 1, rng)
    A, B, _, _ = tables(6000, 4, 4, 2, rng)
    full = (A + 1e-6 * B)[:, :4, :4]
    side = lambda M: np.linalg.solve(np.block([[M, -np.ones((len(M), 4, 1))], [np.ones((len(M), 1, 4)), np.zeros((len(M), 1, 1))]]), np.r_[np.zeros(4), 1.0][None, :, None])[:, :4, 0]
    inside = np.minimum(side(np.swapaxes(full, 1, 2)).min(1), side(full).min(1)) > 0.06
    A, B = A[inside][:150], B[inside][:150]
    clocks = np.unique(np.round(0.3 * 1.03 ** np.arange(175), 2))
    clocks, q, seen = clocks[clocks <= 20], 0.05, {}
    for z in (1e-2, 1e-3, 3e-4):
        r, good, out = Run(A + z * B), np.ones(len(A), bool), []
        for c in clocks:
            while r.t < round(c / z):
                r.step()
            out.append(np.minimum(r.error(r.x), r.error(r.mean())) / z)
            good &= (np.minimum(r.x[0][:, :4].min(1), r.x[1][:, :4].min(1)) > 0.02) & (strengths(A, r.x[0][:, :4], r.x[1][:, :4], r.R[0].sum(1), r.R[1].sum(1)).max(1) < 0.95)
        seen[z] = np.array(out)
        A, B, seen = A[good], B[good], {k: v[:, good] for k, v in seen.items()}      # only tables that keep the conditions go on
    last = {z: np.where((v > q).any(0), len(clocks) - (v > q)[::-1].argmax(0), 0) for z, v in seen.items()}
    at = {z: np.where(k < len(clocks), clocks[np.minimum(k, len(clocks) - 1)], np.inf) for z, k in last.items()}
    tell(f"WAIT, two rotations: {len(A)} tables keep the conditions at all looks up to clock 20, error asked for: size/20")
    for a, b in ((1e-2, 1e-3), (1e-3, 3e-4)):
        both = np.isfinite(at[a]) & np.isfinite(at[b])
        x = at[b][both] / at[a][both]
        gap = np.abs(seen[a] - seen[b])
        tell(f"   {a:g} against {b:g}: there by clock 20 in both {both.sum()}, only in one {(np.isfinite(at[a]) != np.isfinite(at[b])).sum()}; clocks of arrival over 1.25 times apart in {((x > 1.25) | (x < 0.8)).sum()}; the better error/size, largest gap from clock 1 on, median {np.median(gap[clocks >= 1].max(0)):.1e}, worst {gap[clocks >= 1].max():.1e}")


if __name__ == "__main__":
    {"pooled": pooled, "wait": wait}[sys.argv[1]]()
    with open(RESULTS / "th55-revise.md", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"Checks for the revision, th55_revise.py {sys.argv[1]}.\n\n```\n" + "\n".join(say) + "\n```\n\n")
