"""Topic T55, SEEN AFTERWARDS: looks at the test's runs that the plan didn't name. No line hangs on them.

    th55_after.py        -> results/th55-after.md"""
import sys

sys.dont_write_bytecode = True

import numpy as np
import th55_read as D
import th55_run as R

rng = np.random.default_rng(1_108_310)
rows = R.rows("runs-test")
A, B = D.table(rows, 1e-4), D.table(rows, 1e-5)
M, N = [c for c in A if c["main"]], [c for c in B if c["main"]]
tell, band, show, ratio = D.tell, D.band, D.show, D.ratio

tell("1. SECONDS. The reader left out cases where the plain pull never ran for 0.5 ms, that is, where it was quick")
lost = [c for c in M if not np.isfinite(c["ladder_s"])]
tell("   left out:", "; ".join(f"{c['tree'][:40]} {c['kind']} quiet {c['quiet']:.0f} ladder {c['ladder']:.0f}" for c in lost))
kept = [c for c in M if np.isfinite(c["ladder_s"])]
tell(f"   passes on the {len(kept)} cases it kept: {show(band(kept, ratio('quiet', 'ladder'), rng))}")
per = {}                                                                    # microseconds a pass of the pull and of quiet UC, by tree and kind: the longest runs at hand, any size
for r in rows:
    for a in ("pull", "quiet"):
        for z, o in r["runs"].items():
            if a in o:
                per.setdefault((a, r["tree"], r["kind"]), []).append((o[a]["seconds"], o[a]["us"], r["nodes"]))
best = {k: max(v) for k, v in per.items()}
speed = {a: np.median([u / n for (b, *_), (s, u, n) in best.items() if b == a and s > 2e-3]) for a in ("pull", "quiet")}
tell("   microseconds a pass and node, median of runs over 2 ms:", {k: round(float(v), 4) for k, v in speed.items()})
for c in M:
    n = next(r for r in rows if (r["tree"], r["kind"]) == (c["tree"], c["kind"]))
    long = np.isfinite(c["ladder_s"])
    c["l2"] = c["ladder_s"] if long else 1e-6 * speed["pull"] * c["nodes"] * (c["ladder"] + 3)
    c["q2"] = c["quiet_s"] if long else 1e-6 * speed["quiet"] * c["nodes"] * c["quiet"]
tell(f"   seconds, all {len(M)} cases, those {len(lost)} by the medians a node: {show(band(M, ratio('q2', 'l2'), rng))}")

tell("\n2. WHO IS SLOW. Main cases at 1e-4")
for name, S in (("quiet UC needs 200", [c for c in M if c["quiet"] >= 200]), ("only the ladder does", [c for c in M if c["quiet"] < 200])):
    tell(f"   {name}: {len(S)} cases, kinds { {k: sum(c['kind'] == k for c in S) for k in ('noise', 'deal', 'rare')} }, quiet UC over ladder {np.median([c['quiet'] / c['ladder'] for c in S]):.2f}, medians quiet {np.median([c['quiet'] for c in S]):.0f}, ladder {np.median([c['ladder'] for c in S]):.0f}, pull {np.median([c['pull'] for c in S]):.0f}")
first = []
for r in rows:
    o = r["runs"]["0.0001"]
    c = next(c for c in M + [None] if c is None or (c["tree"], c["kind"]) == (r["tree"], r["kind"]))
    if c and o["ladder"]["rungs"] and np.isfinite(o["ladder"]["there"]):
        first.append(min(1.0, o["ladder"]["rungs"][0][0] / o["ladder"]["there"]))
tell(f"   share of the ladder's passes spent on the first rung: median {np.median(first):.0%}, quarters {np.quantile(first, .25):.0%} to {np.quantile(first, .75):.0%}")

tell("\n3. ALL CASES, long or not, 1e-4 and 1e-5")
for z, S in (("1e-4", A), ("1e-5", B)):
    for n in (0, 100, 200, 400):
        for c in S:
            c["try"] = c["ladder"] if n == 0 else c["quiet"] if c["quiet"] <= n else min(n + c["ladder"], R.MOST)
        m = [c for c in S if max(c["ladder"], c["quiet"]) >= 200]
        tell(f"   {z}, {'ladder at once' if n == 0 else f'quiet UC for {n} passes, then the ladder from zero'}: quiet UC over it, main cases {show(band(m, ratio('quiet', 'try'), rng))}; all 210: median {np.median([c['quiet'] / c['try'] for c in S]):.2f}, sum of passes {sum(c['quiet'] for c in S) / sum(c['try'] for c in S):.2f}, over 1.5 times slower in {np.mean([c['try'] > 1.5 * c['quiet'] for c in S]):.0%}")

tell("\n4. TEN TIMES SMALLER, the same cases (S1's) for the others, the cap counted as 10,000")
pair = [(a, b) for a, b in zip(A, B) if a["main"] or b["main"]]
for x in ("ladder", "ladder-half", "jump", "quiet", "uc", "pull"):
    came = [(a, b) for a, b in pair if a[x] < 10_000]
    tell(f"   {x}: median {np.median([b[x] / a[x] for a, b in came]):.2f} of {len(came)} there at 1e-4; quarters {np.quantile([b[x] / a[x] for a, b in came], .25):.2f} to {np.quantile([b[x] / a[x] for a, b in came], .75):.2f}; never at 1e-5 {np.mean([b['no-' + x] for a, b in came]):.0%}")

tell("\n5. STEPS OR ONE JUMP, 1e-4 and 1e-5: jump over ladder", show(band(M + N, ratio("jump", "ladder"), rng)), "; over twice as slow in", f"{np.mean([c['jump'] > 2 * c['ladder'] for c in M + N]):.0%}, the ladder over twice as slow in {np.mean([c['ladder'] > 2 * c['jump'] for c in M + N]):.0%}")
tell("\n6. THE MAIN LINE WITHOUT THE CHANCES (noise and rare card)", show(band([c for c in M if c["kind"] != "deal"], ratio("quiet", "ladder"), rng)))
(R.X.RESULTS / "th55-after.md").write_text("Seen afterwards, no line hangs on it.\n\n```\n" + "\n".join(D.say) + "\n```\n", encoding="utf-8", newline="\n")
