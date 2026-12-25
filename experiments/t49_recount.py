"""Topic 49: groups, effects and verdicts counted again from the raw parts, in plain Python. Nothing here is imported from the topic's other scripts.

    python experiments/t49_recount.py used | fresh | rerun     `rerun`: one fresh part a cell made again, compared byte for byte
"""
import math
import random
import statistics as st
import subprocess
import sys

HOME = "F:/claude-hdd-scratch/rust_mc_cfr-lab/t49/"
EASED = ["pull", "share", "pull+share", "pull+step"]


def run(base, stages, noise, draw, seed):
    """{branch: ln effect}, gauge, {branch: ln effect of the last policy}, gap"""
    v = {}
    for line in open(f"{HOME}parts/{base}-{stages}-{noise}-all-{draw}-{seed}.csv").read().split("\n")[2:-1]:
        what, branch, t, policy, x = line.split(",")
        v.setdefault((what, branch, policy), []).append(float(x))
    mid = {(b, p): math.log(max(sorted(v["second", b, p])[2], 1e-17)) for b in ["keep", *EASED] for p in ("avg", "last")}
    assert all(len(v["second", b, p]) == 5 for b, p in mid)
    assert min(x for b in ["keep", *EASED] for x in v["second", b, "avg"]) > 1e-12
    gauge = math.prod(max(a, 1e-17) / b for a, b in zip(v["second", "keep", "last"], v["second", "keep", "avg"])) ** .2
    return {b: mid[b, "avg"] - mid["keep", "avg"] for b in EASED}, gauge, {b: mid[b, "last"] - mid["keep", "last"] for b in EASED}, v["gap", "keep", "avg"][0]


def band(x, seed=2):
    rnd, n = random.Random(seed), len(x)
    m = sorted(math.fsum(rnd.choices(x, k=n)) / n for _ in range(20_000))
    return math.exp(sum(x) / n), math.exp(m[1000]), math.exp(m[18999])


def group(g):
    return "pull" if g <= 1.5 else "luck" if g >= 2 else "none"


def verdict(b, yes, no, up, excl):
    m, lo, hi = b
    if (m >= yes if up else m <= yes) and not lo <= 1 <= hi:
        return "holds"
    if (m <= no if up else m >= no) and not lo <= excl <= hi:
        return "against"
    return "undecided"


def both(a, b):
    return a if a == b else "undecided"


def main(what):
    draws, six = (range(1, 13), range(1, 7)) if what == "used" else (range(231, 311),) * 2
    say = lambda name, *x: print(f"{name:34}", *x)                             # noqa: E731
    f = lambda b: f"{b[0]:.2f} ({b[1]:.2f} to {b[2]:.2f})"                     # noqa: E731
    data, sort = {}, {}
    for c in [("B", 2, 100), ("B", 6, 100), ("B", 6, 1600), ("A", 2, 100), ("B", 2, 1000 if what == "used" else 10000), ("A", 2, 1000 if what == "used" else 10000)]:
        for d in six if c[1] == 6 else draws:
            seeds = (1,) if what == "used" and c[1] == 6 else (1, 2)
            for s in seeds:
                data[c, d, s] = run(*c, d, s)
            for s in seeds:
                other = run("B", 6, 1700 - c[2], d, 1) if len(seeds) == 1 else data[c, d, 3 - s]
                sort[c, d, s] = group(other[1])
        kinds = {g: [d for (k, d, s), h in sort.items() if k == c and h == g] for g in ("luck", "pull", "none")}
        of = {}
        for (k, d, s), h in sort.items():
            if k == c:
                of.setdefault(d, set()).add(h)
        say(str(c), ", ".join(f"{g}: {len(x)} runs in {len(set(x))} draws" for g, x in kinds.items()), "; draws in two groups", sum(len(x) > 1 for x in of.values()),
            "; luck and pull", sum({"luck", "pull"} <= x for x in of.values()), f"; gap {st.mean(data[k][3] for k in data if k[0] == c):.4f}")
    exact = {d: run("B", 2, 0, d, 1) for d in draws}

    def per(c, b, g=None, last=False):
        """{draw: mean ln effect over its runs in the group}"""
        x = {}
        for (k, d, s), v in data.items():
            if k == c and (g is None or sort[k, d, s] == g):
                x.setdefault(d, []).append(v[2 if last else 0][b])
        return {d: sum(v) / len(v) for d, v in x.items()}

    def over(x, y):
        return [x[d] - y[d] for d in sorted(x.keys() & y.keys())]
    two, ex, ps = ("B", 2, 100), {b: {d: exact[d][0][b] for d in draws} for b in EASED}, "pull+share"
    for tag, g, line3 in (("old", None, 1.5), ("new", "luck", 1.25)):
        x = per(two, ps, g)
        p = band(list(x.values()))
        say(f"{tag} P1{'a' * (tag == 'new')}", f(p), len(x), verdict(p, 1.5 if tag == "old" else 1.25, 1.1, True, 1))
        z = over(x, ex[ps])
        p = band(z)
        say(f"{tag} P2", f(p), len(z), verdict(p, 1.5, 1.1, True, 1.5))
        v = []
        for k in (100, 1600):
            z = over(x, per(("B", 6, k), ps, g))
            p = band(z)
            v.append(verdict(p, line3, 1.1, True, line3))
            say(f"{tag} P3, {k}", f(p), len(z), v[-1])
        say(f"{tag} P3, both", both(*v))
        a, b = (sum(per(two, w, g).values()) / sum(x.values()) for w in ("pull", "share"))
        p = band(over(per(two, "pull", g), per(two, "share", g)))
        line = "holds" if max(a, b) >= .75 and min(a, b) <= .25 else "against" if min(a, b) >= .4 else "between"
        say(f"{tag} P4", f"{a:.2f} and {b:.2f}; pull over share", f(p), line if not p[1] <= 1 <= p[2] else f"undecided (line alone: {line})")
    x = list(per(two, ps, "luck").values())
    out = [math.exp((sum(x) - v) / (len(x) - 1)) for v in x]
    say("P1a, one draw left out", f"{math.exp(sum(x) / len(x)):.4f}; from {min(out):.3f} to {max(out):.3f}; at least 1.25 in {sum(v >= 1.25 for v in out)} of {len(out)}; median draw {math.exp(st.median(x)):.2f}; above 1 in {sum(v > 0 for v in x)}")
    p = band(list(per(two, ps, "pull").values()))
    say("P1b", f(p), len(per(two, ps, "pull")), verdict(p, .67, .9, False, 1))
    p = band(list(per(two, "pull+step", "luck").values()))
    say("P5", f(p), len(per(two, "pull+step", "luck")), verdict(p, 1.05, 1.15, False, 1))
    for c in sorted({k[0] for k in data}):
        for g in ("luck", "pull"):
            for last in (False, True):
                if len(per(c, ps, g)) > 1:
                    say(f"{c} {g}{', last policy' * last}", *(f"{b} {f(band(list(per(c, b, g, last).values())))};" for b in EASED))


def rerun():
    exe = HOME + "bin/t49_easing-3f36e4e+t49.exe"
    for base, step, pull, stages, noise, draw, seed in (("B", 3.7, .027, 2, 100, 287, 2), ("A", 1, .1, 2, 10000, 240, 1), ("B", 3.7, .027, 2, 0, 301, 1), ("B", 3.7, .027, 6, 100, 263, 1), ("B", 3.7, .027, 6, 1600, 255, 2)):
        now = subprocess.run([exe, "run", f"file:{HOME}trees/chain-{draw}-{stages}.tree", str(step), str(pull), "0.05", str(noise), str(seed), ",".join(["keep", *EASED])], capture_output=True, text=True, creationflags=0x40).stdout
        old = open(f"{HOME}parts/{base}-{stages}-{noise}-all-{draw}-{seed}.csv").read().split("\n", 1)[1]
        rows = now.count("\n")
        assert rows == 1 + 2 + 5 * 12 + 1 + stages
        print(base, stages, noise, draw, seed, "the same" if now == old else "DIFFERENT", f"{rows} lines")


rerun() if sys.argv[1] == "rerun" else main(sys.argv[1])
