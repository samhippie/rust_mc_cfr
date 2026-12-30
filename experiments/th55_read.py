"""Reads topic T55's runs by the lines of topics/theory/side-3/T55.md. Committed before the first test draw.

    th55_read.py trial|test        -> results/th55-read[-trial].md, results/th55-cases[-trial].csv         (test: with the lot `more`, if it was needed)
Passes: `there` of th55_run.py. A ladder pays two passes for each own look up to there. Whatever isn't there within 10,000 (paid) passes counts as 10,000.
Bands: 95%, the statistic over 4,000 redraws of whole trees."""
import csv
import sys

sys.dont_write_bytecode = True

import numpy as np
import th55_run as R

CAP, NEED, DRAWS = 10_000, 200, 4000
OWN = R.looks(CAP, 1.2)
say = []


def tell(*a):
    say.append(" ".join(map(str, a)))
    print(*a)


def cost(n, price=2):
    """A ladder's passes with its own looks. price 4: looks at the rung's game AND at the true one, and the answer is known at the first own look from `there` on"""
    n = float(n)
    if not np.isfinite(n):
        return CAP
    if price == 4:
        n = next((t for t in OWN if t >= n), CAP)
    return min(n + price * sum(t <= n for t in OWN), CAP)


plain = lambda n: min(float(n), CAP)


def table(rows, size):
    """One dict a case"""
    out = []
    for r in rows:
        o = r["runs"][repr(size)]
        slow = [v for z in r["runs"].values() for a, v in z.items() if a == "pull"]
        longest = max(slow, key=lambda v: v["seconds"])
        c = dict(tree=r["tree"], kind=r["kind"], group=r["group"], family=r["family"], nodes=r["nodes"], size=size, **{a: cost(v["there"]) for a, v in o.items() if a[:6] == "ladder" or a == "jump"},
                 strict=cost(o["ladder"]["there"], 4), **{a: plain(o[a]["there"]) for a in ("pull", "uc", "quiet")},
                 **{f"no-{a}": not np.isfinite(v["there"]) or (a[:6] == "ladder" or a == "jump") and cost(v["there"]) >= CAP for a, v in o.items()})
        c["quiet_s"] = o["quiet"]["seconds"]                                # the lab's clock, up to there or to the cap
        c["ladder_s"] = 1e-6 * longest["us"] * (c["ladder"] + len(o["ladder"]["rungs"])) if longest["seconds"] > 5e-4 else np.nan      # its passes are the pull's; a new rung counts as one more
        c["early"] = np.isfinite(o["ladder"]["there"]) and (len(o["ladder"]["rungs"]) < round(np.log10(R.BIG / size)) or o["ladder"]["there"] < o["ladder"]["rungs"][-1][0])
        c["main"] = max(c["ladder"], c["quiet"]) >= NEED
        out.append(c)
    return out


def band(cases, stat, rng):
    """(stat, low, high) over redraws of trees"""
    if not cases:
        return np.nan, np.nan, np.nan
    by = {}
    for c in cases:
        by.setdefault(c["tree"], []).append(c)
    groups = list(by.values())
    v = [stat([c for i in rng.integers(len(groups), size=len(groups)) for c in groups[i]]) for _ in range(DRAWS)]
    v = [x for x in v if np.isfinite(x)]
    return float(stat(cases)), *(float(q) for q in np.quantile(v, (0.025, 0.975)))


show = lambda b: f"{b[0]:.2f} [{b[1]:.2f}, {b[2]:.2f}]"
ratio = lambda a, b: lambda S: np.median([c[a] / c[b] for c in S])
trees = lambda S: len({c["tree"] for c in S})
between = lambda b, low, high: "HOLDS" if low < b[1] and b[2] < high else "FAILS" if b[2] < low or b[1] > high else "UNDECIDED"
above = lambda b, x: "HOLDS" if b[1] > x else "FAILS" if b[2] < x else "UNDECIDED"


def clock(rows, kinds, rng):
    """S4: the plain pull at 1e-3 and 1e-4, told from ten times the change. Miss of the long ones that came, and what was told of those that didn't"""
    out, never = [], []
    for r in rows:
        if r["kind"] not in kinds:
            continue
        for z in (1e-3, 1e-4):
            x, y = r["runs"][repr(10 * z) if z == 1e-4 else "0.01"]["pull"]["there"], r["runs"][repr(z)]["pull"]["there"]
            x0, y0 = r["easy"][repr(10 * z) if z == 1e-4 else "0.01"], r["easy"][repr(z)]
            if not np.isfinite(x) or not (y >= 3 * y0):
                continue
            told = 10 * x if x >= 1.5 * x0 else y0
            if np.isfinite(y):
                out.append(dict(tree=r["tree"], miss=abs(np.log(told / y))))
            else:
                never.append(told > CAP / 1.5)
    b = band(out, lambda S: np.exp(np.median([c["miss"] for c in S])), rng)
    return b, out, never


def answer(rows, write=None):
    rng = np.random.default_rng(1_108_300)
    A, B = table(rows, 1e-4), table(rows, 1e-5)
    M, N = [c for c in A if c["main"]], [c for c in B if c["main"]]
    got = {}
    tell(f"{len(A)} cases on {trees(A)} trees. Either the ladder (paid) or quiet UC needs {NEED} passes: {len(M)} cases on {trees(M)} trees at 1e-4, {len(N)} on {trees(N)} at 1e-5")
    for name, S in (("1e-4", M), ("1e-5", N)):
        tell(f"  {name}: medians, passes:", ", ".join(f"{a} {np.median([c[a] for c in S]):.0f} (never {sum(c['no-' + a] for c in S)})" for a in ("ladder", "ladder-half", "jump", "quiet", "uc", "pull")))
    b = band(M, ratio("quiet", "ladder"), rng)
    solved = [c for c in M if not (c["no-uc"] and c["no-quiet"])]
    missed = float(np.mean([c["no-ladder"] for c in solved])) if solved else 0.0
    kinds = {k: band([c for c in M if c["kind"] == k], ratio("quiet", "ladder"), rng) for k in ("noise", "deal", "rare")}
    got["main"] = "MORE TREES NEEDED" if trees(M) < 30 else "YES" if b[1] > 1.5 and missed <= 0.05 else "NO" if b[2] < 1.5 or missed > 0.15 else "UNDECIDED"
    tell(f"\nMAIN LINE, 1e-4: quiet UC's passes over the ladder's {show(b)}; of {len(solved)} cases that UC or quiet UC solves the ladder misses {missed:.1%}: {got['main']}")
    tell("  by kind:", "; ".join(f"{k} {show(v)} ({sum(c['kind'] == k for c in M)} cases, {trees([c for c in M if c['kind'] == k])} trees){'' if v[1] > 1 else ' - band not above 1, a yes does not hold for it'}" for k, v in kinds.items()))
    for title, S in (("by group", [[c for c in M if c["group"] == g] for g in ("small", "large")]), ("by family", [[c for c in M if c["family"] == f] for f in R.X.FAMILIES])):
        tell(f"  {title}:", "; ".join(f"{(s[0]['group'] if title == 'by group' else s[0]['family'])} {np.median([c['quiet'] / c['ladder'] for c in s]):.2f} ({len(s)})" for s in S if s))
    tell(f"  slower than quiet UC in {np.mean([c['quiet'] < c['ladder'] for c in M]):.0%}, over 1.5 times slower in {np.mean([1.5 * c['quiet'] < c['ladder'] for c in M]):.0%}. At 1e-5: {show(band(N, ratio('quiet', 'ladder'), rng))}. UC over the ladder: 1e-4 {show(band(M, ratio('uc', 'ladder'), rng))}, 1e-5 {show(band(N, ratio('uc', 'ladder'), rng))}")
    rest = [c for c in A if not c["main"]]
    tell(f"  the other {len(rest)} cases (both under {NEED}): quiet UC over the ladder {np.median([c['quiet'] / c['ladder'] for c in rest]) if rest else np.nan:.2f}, medians {np.median([c['quiet'] for c in rest]) if rest else np.nan:.0f} and {np.median([c['ladder'] for c in rest]) if rest else np.nan:.0f} passes")
    pair = [dict(a, small=c["ladder"]) for a, c in zip(A, B) if a["main"] or c["main"]]
    v = band(pair, ratio("small", "ladder"), rng)
    got["S1"] = "HOLDS" if v[2] < 1.5 else "FAILS" if v[1] > 3 else "UNDECIDED"
    tell(f"\nS1, the ladder at 1e-5 over 1e-4: {show(v)}, {len(pair)} cases: {got['S1']}   (plain pull where it came at both: {np.median([c['pull'] / a['pull'] for a, c in zip(A, B) if a['main'] and not c['no-pull']] or [np.nan]):.2f})")
    v = band(M, ratio("ladder-half", "ladder"), rng)
    got["S2"] = between(v, 0.8, 1.25)
    tell(f"S2, half prediction's ladder over the pull's: {show(v)}: {got['S2']}")
    both = M + N
    j, l = sum(c["no-jump"] for c in both), sum(c["no-ladder"] for c in both)
    v = band(both, lambda S: np.mean([float(c["no-jump"]) - float(c["no-ladder"]) for c in S]), rng)
    got["S3"] = "HOLDS" if j >= 2 * l and v[1] > 0 else "FAILS" if j <= l else "UNDECIDED"
    tell(f"S3, one magnification and a jump misses {j} of {len(both)}, the ladder {l}; difference of the shares {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]: {got['S3']}")
    for name, kinds in (("S4 noise and chances", ("noise", "deal")), ("S4 rare card", ("rare",))):
        v, came, never = clock(rows, kinds, rng)
        got[name] = "TOO FEW" if len(came) < 12 else "HOLDS" if v[2] < 1.25 else "FAILS" if v[1] > 1.25 else "UNDECIDED"
        tell(f"{name}, plain pull told from ten times the change: miss {show(v)}, {len(came)} long ones that came, over 1.5 in {np.mean([c['miss'] > np.log(1.5) for c in came]) if came else np.nan:.0%}; {len(never)} never came, told so in {np.mean(never) if never else np.nan:.0%}: {got[name]}")
    T = [c for c in M if np.isfinite(c["ladder_s"])]
    v = band(T, ratio("quiet_s", "ladder_s"), rng)
    got["S5"] = above(v, 1.5)
    tell(f"S5, the main line in seconds of the lab's program: {show(v)}, {len(T)} cases: {got['S5']}. A pass of quiet UC over one of the pull: {np.median([c['quiet_s'] / c['quiet'] / (c['ladder_s'] / c['ladder']) for c in T]) if T else np.nan:.2f}")
    v = band([dict(c, need=max(c["strict"], c["quiet"]) >= NEED) for c in A if max(c["strict"], c["quiet"]) >= NEED], ratio("quiet", "strict"), rng)
    got["S6"] = above(v, 1.5)
    tell(f"S6, no free look (four passes a look, known only at an own look): {show(v)}: {got['S6']}. The ladder was there before its last rung in {np.mean([c['early'] for c in M]):.0%} of the cases")
    K = [c for c in both if "ladder-blind" in c]
    v = band(K, ratio("ladder-blind", "ladder"), rng)
    got["S7"] = between(v, 0.8, 1.25)
    tell(f"S7, rare card, new places not known over known: {show(v)}, {len(K)} cases, never {sum(c['no-ladder-blind'] for c in K)} against {sum(c['no-ladder'] for c in K)}, the same in {np.mean([c['ladder-blind'] == c['ladder'] for c in K]) if K else np.nan:.0%}: {got['S7']}")
    if write:
        keys = ["tree", "group", "family", "kind", "nodes", "size", "main", "ladder", "ladder-half", "jump", "ladder-blind", "strict", "quiet", "uc", "pull", "early", "ladder_s", "quiet_s"]
        with open(write, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow([k + ("" if k in keys[:7] + ["early"] or k[-2:] == "_s" else "_passes") for k in keys])
            w.writerows([[f"{c[k]:.4g}" if isinstance(c.get(k), float) and k not in ("size",) else c.get(k, "") for k in keys] for c in A + B])
    return got


def test():
    """Made-up rows with a known answer: 40 trees, three kinds. Quiet UC takes 4 times the ladder's paid passes, except where told"""
    rng = np.random.default_rng(1_109_950)

    def rows(times, miss=0, half=1.0, grow=1.0, off=1.0, blind=1.0):
        out = []
        for i in range(40):
            for k in ("noise", "deal", "rare"):
                n = float(rng.integers(150, 500))
                run = {}
                for z, g in ((1e-2, 0), (1e-3, 0), (1e-4, 1.0), (1e-5, grow)):
                    o = {"pull": dict(there=min(30 / z, 1e9) * (off if z == 1e-4 else 1) if z >= 1e-4 else np.inf, us=10.0, seconds=0.05)}
                    if z <= 1e-4:
                        gone = i < miss
                        o |= {"ladder": dict(there=np.inf if gone else n * g, rungs=[(5, 0), (6, 0), (7, 0)][:3 if z < 5e-5 else 2]), "ladder-half": dict(there=n * g * half, rungs=[(5, 0)]), "jump": dict(there=np.inf if i < 6 + miss else n, rungs=[(5, 0)])}
                        o["ladder"] |= dict(us=1, look=1)
                        q = times * cost(n * g)
                        o |= {a: dict(there=q, us=12.0, seconds=12e-6 * q) for a in ("quiet", "uc")}
                        if k == "rare":
                            o["ladder-blind"] = dict(there=n * g * blind, rungs=[(5, 0)])
                    run[repr(z)] = o
                out.append(dict(tree=str(i), kind=k, group="small", family="duel", nodes=100, easy={repr(z): 10.0 for z in (1e-2, 1e-3, 1e-4, 1e-5)}, runs=run))
        return out
    for text, args, want in (("quiet UC 4 times as many passes", dict(times=4), dict(main="YES", S1="HOLDS", S2="HOLDS", S3="HOLDS", S5="HOLDS", S7="HOLDS") | {"S4 noise and chances": "HOLDS"}),
                             ("as many", dict(times=1), dict(main="NO", S5="FAILS", S6="FAILS")),
                             ("4 times, 8 of 40 trees missed", dict(times=4, miss=8), dict(main="NO", S3="UNDECIDED")),
                             ("half's ladder 2 times, 1e-5 four times, clock off by 2, blind twice", dict(times=4, half=2.2, grow=4.5, off=2, blind=2.2), dict(main="YES", S1="FAILS", S2="FAILS", S7="FAILS") | {"S4 rare card": "FAILS"})):
        print("\n##", text)
        got = answer(rows(**args))
        bad = {k: (v, got[k]) for k, v in want.items() if got[k] != v}
        print("   as wanted" if not bad else f"   WRONG: {bad}")


if __name__ == "__main__":
    kind = sys.argv[1]
    rows = R.rows(f"runs-{kind}") + (R.rows("runs-more") if kind == "test" else [])
    end = "-trial" if kind == "trial" else ""
    answer(rows, R.X.RESULTS / f"th55-cases{end}.csv")
    (R.X.RESULTS / f"th55-read{end}.md").write_text("```\n" + "\n".join(say) + "\n```\n", encoding="utf-8", newline="\n")
