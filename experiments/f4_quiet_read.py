"""Reads the runs of f4_quiet.py by the lines of topics/theory/side-2/F4.md.
    f4_quiet_read.py            -> results/f4-quiet.md and results/f4-quiet-passes.csv
    f4_quiet_read.py known      the reviewer's stored runs through this reader: his numbers must come out (0.54 and 0.82 on 150 trees, 0.55 and 0.85 on 70)
    f4_quiet_read.py trial      the trial's runs, to see that every part works
Passes to an error: the first look from which on the better of last strategy, average and last restart point stays at or below it. Never: 10,001, or the tree's own cap + 1.
Bands: exact, from the order statistics, at least 95%."""
import csv
import json
import re
import sys

sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import beta, binom

import f4_quiet as F

MARKS = (1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10)
say = []


def tell(*x):
    say.append(" ".join(map(str, x)))
    print(say[-1])


def stays(a, m, most, at=None):
    e, at = np.minimum(a["last"], a["average"]), at or a["at"]
    bad = np.flatnonzero(~(e <= m))
    k = bad[-1] + 1 if len(bad) else 0
    return at[k] if k < len(e) else most + 1


def middle(v):
    """Median, and the order statistics that hold it in at least 95% of cases"""
    v, n, k = np.sort(np.asarray(v, float)), len(v), 0
    while 2 * binom.cdf(k, n, .5) <= .05:
        k += 1
    return (float(np.median(v)), float(v[k - 1]), float(v[n - k])) if k else (float(np.median(v)) if n else np.nan, 0.0, np.inf)


def b(v):
    return "{:.2f} [{:.2f}, {:.2f}]".format(*middle(v))


def share(k, n):
    return f"{k}/{n}" + (f" ({k / n:.0%}, {beta.ppf(.025, k, n - k + 1) if k else 0:.0%} to {beta.ppf(.975, k + 1, n - k) if k < n else 1:.0%})" if n else "")


def apart(p, q):
    """How often p is over 2 times quicker than q, and how often over 2 times slower or never there while q is"""
    return int((q > 2 * p).sum()), int((p > 2 * q).sum())


def table(rows, arms, marks=MARKS):
    return {a: np.array([[stays(r["arms"][a], m, r["most"]) for m in marks] for r in rows], float) for a in arms}


def missing(P, a, rows, i=5):
    return int(sum(p > r["most"] for p, r in zip(P[a][:, i], rows)))


def free(a, before=100):
    """UC's clock without the checks it made before pass `before`: the same run, only its early checks cost nothing"""
    out = []
    for w in a["at"]:
        out.append(w - sum(e[3] for e in a["early"] if e[0] < before and e[1] + e[3] <= w))
    return out


def part(title, rows, arms):
    """The arms side by side"""
    P = table(rows, arms)
    tell(f"\n## {title}: {len(rows)} games\n")
    tell("| | " + " | ".join(f"{m:.0e}" for m in MARKS) + " |\n|" + "---|" * 7)
    for a in arms:
        tell(f"| {a}: median passes | " + " | ".join(f"{np.median(P[a][:, i]):.0f}" for i in range(6)) + " |")
        tell(f"| {a}: all games together | " + " | ".join(f"{P[a][:, i].sum():.0f}" for i in range(6)) + " |")
        tell(f"| {a}: never there | " + " | ".join(str(missing(P, a, rows, i)) for i in range(6)) + " |")
    for a, c in [("q100", c) for c in arms if c != "q100"] + [(a, "uc") for a in arms if a not in ("uc", "q100")]:
        tell(f"| {a} over {c} | " + " | ".join(b(P[a][:, i] / P[c][:, i]) for i in range(6)) + " |")
        tell(f"| over 2 times quicker / slower | " + " | ".join("{} / {}".format(*apart(P[a][:, i], P[c][:, i])) for i in range(6)) + " |")
    return P


def main_line(P, rows, name):
    x, y = middle(P["q100"][:, 1] / P["half"][:, 1]), middle(P["q100"][:, 3] / P["uc"][:, 3])
    more = missing(P, "q100", rows) - missing(P, "uc", rows)
    ok = x[2] < 1.05, y[2] < 1.05, more <= 0.02 * len(rows)
    no = x[1] > 1.05, y[1] > 1.05, more >= 0.05 * len(rows) and more > 0
    tell(f"\n**{name}.** To 1e-3 over half prediction {x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}], to 1e-6 over UC {y[0]:.3f} [{y[1]:.3f}, {y[2]:.3f}], not at 1e-10 {missing(P, 'q100', rows)} against UC's {missing(P, 'uc', rows)} of {len(rows)}: "
         f"{'YES' if all(ok) else 'NO' if any(no) else 'UNDECIDED'} (parts that hold: {ok}, that say no: {no})")


def harm(P, title, i):
    q, s = apart(P["q100"][:, i], P["uc"][:, i])
    lo = beta.ppf(.025, s, q + 1) if s else 0
    word = "BREAKS" if lo > .5 else "NO WORSE" if s <= q else "UNDECIDED"
    tell(f"{title}, to {MARKS[i]:.0e}: quiet UC over 2 times slower or never in {s}, over 2 times quicker in {q}: {word}; ratio {b(P['q100'][:, i] / P['uc'][:, i])}")


def base(name):
    return re.sub(r"\+.*", "", name)


def why(rows, P):
    tell(f"\n## Why: UC's early checks, {len(rows)} games\n")
    early = [[e for e in r["arms"]["uc"]["early"] if e[0] < 100] for r in rows]
    cost = np.array([sum(e[3] for e in v) for v in early])
    real = np.array([sum(e[2] in ("average", "extrapolated") for e in v) for v in early])
    kept = np.array([sum(e[2] == "reanchor" for e in v) for v in early])
    tell(f"Before pass 100 UC makes {np.median([len(v) for v in early]):.0f} checks (median). They cost {np.median(cost):.0f} passes ({np.quantile(cost, .1):.0f} to {np.quantile(cost, .9):.0f} in 8 of 10 games).")
    tell(f"Restarts from the average or a projection before pass 100: median {np.median(real):.0f} (mean {real.mean():.1f}; 0 in {int((real == 0).sum())} games). Checks after which only the average starts anew: {np.median(kept):.0f}.")
    to = [e[2] for v in early for e in v]
    tell(f"Kinds of all {len(to)} early checks:", {k: to.count(k) for k in dict.fromkeys(to)})
    gain = [np.nanmin(e[4:6]) / e[6] for v in early for e in v if e[2] in ("average", "extrapolated") and e[6] > 0]
    if gain:
        tell(f"At an early restart the point it goes on from has {np.median(gain):.2f} times the error of the strategy it leaves (median)")
    Q = np.array([[stays(r["arms"]["uc"], m, r["most"], free(r["arms"]["uc"])) for m in MARKS] for r in rows], float)
    tell("\n| | " + " | ".join(f"{m:.0e}" for m in MARKS) + " |\n|" + "---|" * 7)
    for t, x, y in (("the checks' cost: UC with free early checks over UC", Q, P["uc"]), ("the restarts: quiet UC over UC with free early checks", P["q100"], Q), ("both: quiet UC over UC", P["q100"], P["uc"])):
        tell(f"| {t} | " + " | ".join(b(x[:, i] / y[:, i]) for i in range(6)) + " |")
    for i in (1, 3):
        m = middle(P["q100"][:, i] / Q[:, i])
        tell(f"| RESTART LINE to {MARKS[i]:.0e} | {'early restarts SPOIL' if m[2] < 1 else 'early restarts HELP' if m[1] > 1 else 'NEITHER SHOWN'} |")
    x = [apart(P["q100"][:, i], Q[:, i]) for i in range(6)]
    tell("| quiet UC against UC with free early checks, over 2 times quicker / slower | " + " | ".join("{} / {}".format(*v) for v in x) + " |")
    tell("| all games together: UC, with free early checks, quiet | " + " | ".join(f"{P['uc'][:, i].sum():.0f}, {Q[:, i].sum():.0f}, {P['q100'][:, i].sum():.0f}" for i in range(6)) + " |")
    many = real >= np.median(real)
    for t, k in ((f"games with {np.median(real):.0f} early restarts or more ({many.sum()})", many), (f"fewer ({(~many).sum()})", ~many)):
        if k.sum() > 5:
            tell(f"| the restarts, {t} | " + " | ".join(b(P["q100"][k, i] / Q[k, i]) for i in range(6)) + " |")


def number(rows, P):
    tell(f"\n## 30, 100 or 300: {len(rows)} games\n")
    L = np.exp(np.mean([np.log(P[a][:, 3]) for a in F.ARMS], axis=0))                      # a game's length: the six arms' passes to 1e-6, geometric mean, so that no arm picks its own games
    cut = np.quantile(L, [1 / 3, 2 / 3])
    groups = [("all", np.ones(len(L), bool)), (f"short, under {cut[0]:.0f} passes to 1e-6", L < cut[0]), (f"middle, to {cut[1]:.0f}", (L >= cut[0]) & (L < cut[1])), ("long", L >= cut[1])]
    tell("| passes over those of 100 | " + " | ".join(f"{m:.0e}" for m in MARKS) + " |\n|" + "---|" * 7)
    for t, k in groups:
        for a in ("q30", "q300"):
            tell(f"| {a[1:]}, {t} ({k.sum()}) | " + " | ".join(b(P[a][k, i] / P["q100"][k, i]) for i in range(6)) + " |")
    m = {(a, t[:4], i): middle(P[a][k, i] / P["q100"][k, i]) for t, k in groups for a in ("q30", "q300") for i in (1, 3)}
    flat = all(0.95 <= m[a, "all", i][0] <= 1.05 for a in ("q30", "q300") for i in (1, 3))
    hangs = m["q30", "shor", 3][2] < 1 and m["q300", "long", 3][2] < 1
    tell(f"| NUMBER LINE | {'IT HANGS ON THE GAME' if hangs else 'ANY OF THE THREE' if flat else '100' if all(m[a, 'all', i][0] >= 1 for a in ('q30', 'q300') for i in (1, 3)) else 'OPEN'} |")
    for a in ("uc", "q30", "q100", "q300"):
        best = np.min([P[c] for c in ("uc", "q30", "q100", "q300")], axis=0)
        tell(f"| {a}: 90 of 100 games within so many times the best of UC, 30, 100, 300 | " + " | ".join(f"{np.quantile(P[a][:, i] / best[:, i], .9):.2f}" for i in range(6)) + " |")


def short_runs(rows, arms=("uc", "q30", "q100", "half", "c23")):
    tell(f"\n## A run that ends early: error of the best strategy at hand after so many passes, {len(rows)} games\n")
    at = (10, 20, 30, 50, 75, 100, 150)

    def error(a, t):
        k = np.searchsorted(a["at"], t, side="right") - 1                                 # the last look that isn't later
        return max(min(a["last"][k], a["average"][k]), 1e-12)
    E = {a: np.array([[error(r["arms"][a], t) for t in at] for r in rows]) for a in arms}
    tell("| | " + " | ".join(map(str, at)) + " |\n|" + "---|" * (len(at) + 1))
    for a in arms:
        tell(f"| {a}: median error | " + " | ".join(f"{np.median(E[a][:, i]):.1e}" for i in range(len(at))) + " |")
    for c in ("uc", "half"):
        tell(f"| q100 over {c} | " + " | ".join(b(E["q100"][:, i] / E[c][:, i]) for i in range(len(at))) + " |")
    who = np.array([[r["arms"]["q100"]["last"][k] < r["arms"]["q100"]["average"][k] for k in [np.searchsorted(r["arms"]["q100"]["at"], t, side="right") - 1 for t in at]] for r in rows])
    tell("| q100: the last strategy is the better one | " + " | ".join(f"{who[:, i].mean():.0%}" for i in range(len(at))) + " |")


def seconds(rows, arms):
    tell(f"\n## Seconds, one thread, {len(rows)} larger trees\n")
    P = table(rows, arms)
    S = {a: P[a] * np.array([[r["arms"][a]["pass"]] for r in rows]) for a in arms}
    tell("| | " + " | ".join(f"{m:.0e}" for m in MARKS) + " |\n|" + "---|" * 7)
    for a in arms:
        tell(f"| {a}: seconds of all trees together | " + " | ".join(f"{S[a][:, i].sum():.2f}" for i in range(6)) + " |")
        tell(f"| {a}: median seconds | " + " | ".join(f"{np.median(S[a][:, i]):.3f}" for i in range(6)) + " |")
    for c in [a for a in arms if a != "q100"]:
        tell(f"| q100 over {c}, seconds | " + " | ".join(b(S["q100"][:, i] / S[c][:, i]) for i in range(6)) + " |")
    for a in arms:
        tell(f"a pass of {a} over one of half prediction: {b([r['arms'][a]['pass'] / r['arms']['half']['pass'] for r in rows])}")
    tell("Tree by tree, passes to 1e-3, 1e-6, 1e-10:")
    for k, r in enumerate(rows):
        tell(f"- {r['name']} ({r['nodes']} nodes, at most {r['most']} passes): " + "; ".join(f"{a} {', '.join(str(int(P[a][k, i])) if P[a][k, i] <= r['most'] else 'never' for i in (1, 3, 5))}" for a in arms))


def read(kinds=None):
    got = {k: F.rows(f"runs-{k}-*.jsonl") for k in F.SETS} if kinds is None else kinds
    more = {x["name"]: x["arms"] for x in got.pop("large-more", [])}
    if got.get("large") and all(x["name"] in more for x in got["large"]):
        got["large"] = [x | {"arms": x["arms"] | more[x["name"]]} for x in got["large"]]
    order = {(r["set"], r["name"]): i for i, r in enumerate(csv.DictReader(open(F.GAMES, encoding="utf-8")))} if kinds is None else {}
    out = []
    tell("# F4, all numbers\n\nuc: UC. q30, q100, q300: UC without checks before that pass. half: half prediction. c23: `pdcfr+/pull:23`. Passes to an error (share of the payoff range), brackets are 95% bands of the median.")
    for kind, rows in got.items():
        if not rows:
            continue
        rows.sort(key=lambda r: order.get((kind, r["name"]), 0))
        arms = [a for a in F.ARMS if all(a in r["arms"] for r in rows)]
        P = part(kind, rows, arms)
        for r, *v in zip(rows, *(P[a] for a in arms)):
            out += [[kind, r["name"], r["family"], r["nodes"], r["most"], a, *map(int, p), f"{1e6 * r['arms'][a]['pass']:.2f}"] for a, p in zip(arms, v)]
        if "half" in arms:
            main_line(P, rows, "MAIN LINE" if kind == "fresh" else f"The main line's sums on `{kind}`, no verdict of its own")
        if kind == "fresh":
            for f in F.FAMILIES:
                k = np.array([r["family"] == f for r in rows])
                if k.any():
                    tell(f"- {f} ({k.sum()}): to 1e-3 over half {b(P['q100'][k, 1] / P['half'][k, 1])}, to 1e-6 over UC {b(P['q100'][k, 3] / P['uc'][k, 3])}, to 1e-10 {b(P['q100'][k, 5] / P['uc'][k, 5])}")
            names, rng = np.array([base(r["name"]) for r in rows]), np.random.default_rng(1_052_990)
            of = [np.flatnonzero(names == n) for n in np.unique(names)]
            draws = [np.concatenate([of[k] for k in rng.integers(len(of), size=len(of))]) for _ in range(2000)]
            for t, i, c in (("to 1e-3 over half", 1, "half"), ("to 1e-6 over UC", 3, "uc")):
                q = P["q100"][:, i] / P[c][:, i]
                tell(f"- whole base games drawn again ({len(of)}), {t}: {np.quantile([np.median(q[d]) for d in draws], .025):.3f} to {np.quantile([np.median(q[d]) for d in draws], .975):.3f}")
            why(rows, P)
            number(rows, P)
            short_runs(rows)
        if kind == "easy":
            d = P["q100"][:, 5] - P["uc"][:, 5]
            x = middle(P["q100"][:, 5] / P["uc"][:, 5])
            tell(f"\n**EASY LINE.** To 1e-10 quiet UC over UC {x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}], passes more: median {np.median(d):.0f}, largest {d.max():.0f}, slower in {share(int((d > 0).sum()), len(d))}: "
                 f"{'CHEAP' if np.median(d) <= 50 and d.max() <= 300 else 'DEAR' if np.median(d) > 100 or (d > 300).mean() > .1 else 'BETWEEN'}")
        if kind == "stuck":
            tell("")
            for i in (3, 4, 5):
                harm(P, "**STUCK LINE**" if i == 3 else "beside it", i)
        if kind in ("stuck", "old"):
            for k, r in enumerate(rows):
                tell(f"- {r['name']} ({r['nodes']}, at most {r['most']}): to 1e-3, 1e-6, 1e-8, 1e-10 " + "; ".join(f"{a} {', '.join(str(int(P[a][k, i])) if P[a][k, i] <= r['most'] else 'never' for i in (1, 3, 4, 5))}" for a in arms)
                     + f"; error at the end uc {min(r['arms']['uc']['last'][-1], r['arms']['uc']['average'][-1]):.0e}, q100 {min(r['arms']['q100']['last'][-1], r['arms']['q100']['average'][-1]):.0e}")
        if kind == "large":
            seconds(rows, arms)
    if kinds is None:
        (F.RESULTS / "f4-quiet.md").write_text("\n".join(say) + "\n", encoding="utf-8", newline="\n")
        with open(F.RESULTS / "f4-quiet-passes.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows([["set", "name", "family", "nodes", "cap", "arm", *(f"to_{m:.0e}" for m in MARKS), "microseconds_a_pass"], *out])


def known():
    """The reviewer's runs, through this reader"""
    load = lambda folder, pattern: [json.loads(x) for f in sorted(F.HOME.parent.glob(f"{folder}/{pattern}")) for x in open(f, encoding="utf-8")]
    for name, new, old, key in (("150 trees, he has 0.54 [0.50, 0.57] and 0.82 [0.75, 0.91]", "again-fresh-*.jsonl", ("T54-recount", "runs-fresh-*.jsonl"), "name"),
                                ("70 trees, he has 0.55 [0.52, 0.60] and 0.85 [0.75, 0.95]", "late-*.jsonl", ("T54", "lab-runs-*.jsonl"), "game")):
        had, q = {x[key]: x["arms"] for x in load(*old)}, []
        for x in load("RV2", new):
            u = had[x["name"]]["uc"]
            q.append([stays(x["arms"]["late"], m, 10_000) / stays(u, m, 10_000, u.get("at") or F.looks(10_000)) for m in (1e-3, 1e-6)])
        q = np.array(q)
        print(name, "| here", len(q), b(q[:, 0]), b(q[:, 1]))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "known":
        known()
    elif what == "trial":
        x = F.rows("trial.jsonl")
        read({"fresh": x, "easy": x, "stuck": x, "large": x})
    else:
        read()
